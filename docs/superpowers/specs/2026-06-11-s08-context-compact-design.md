# S08 Context Compact 设计说明

日期：2026-06-11

## 目标

在 `my-agent` 中实现 `learn-claude-code/s08_context_compact` 的上下文压缩能力，让长会话不会无限堆积 `messages`。S08 要保留 S01-S07 的 provider、tool registry、hooks、todo、subagent、skill loading 等边界，同时新增一条“便宜优先、昂贵最后”的压缩管线。

S08 完成后，父代理应具备：

- 每次模型调用前运行三层零 API 预处理：大工具结果落盘、消息中段裁剪、旧工具结果占位。
- 超过估算上下文阈值时，使用现有 `ChatProvider` 抽象调用模型生成摘要。
- 新增 `compact` 工具，让模型可以主动触发手动压缩。
- 遇到 prompt-too-long 类错误时，执行一次 reactive compact 后重试。
- 把完整 transcript 写入 `.transcripts/`，把大工具输出写入 `.task_outputs/tool-results/`。

## 非目标

- 不实现 Claude Code 生产版的 contextCollapse、sessionMemoryCompact、readFileState 或压缩后自动恢复最近文件。
- 不引入 tokenizer；阈值使用字符长度估算。
- 不改造 provider 协议为流式接口。
- 不让子代理默认获得 `compact` 工具；子代理仍使用 S06 的短生命周期和 `max_turns` 兜底。
- 不实现 transcript 检索工具；transcript 只是恢复记录。

## 方案取舍

### 方案 A：集中在 `AgentLoop` 内联实现

把所有压缩函数直接放进 `my_agent/core/loop.py`。优点是文件数量少，调用路径直观。缺点是 `AgentLoop` 会同时负责 hooks、todo 约束、工具分发、子代理上限、压缩、持久化和错误恢复，文件职责过重，后续 S09 memory 很难接入。

### 方案 B：新增 `core.compaction` 模块和 `CompactTool`

这是采用方案。`my_agent/core/compaction.py` 负责消息变换、落盘、摘要和 reactive retry 状态；`my_agent/tools/compact.py` 只声明 `compact` 工具和返回一个可识别的工具结果。`AgentLoop` 只在固定位置调用 compaction manager，不拥有压缩细节。

### 方案 C：只实现 L1-L3，推迟 L4 摘要

优点是实现风险最低，完全不需要额外模型调用。缺点是偏离 S08 的核心：前三层只是便宜压缩，真正长期运行仍需要 LLM 摘要和 reactive compact。

推荐并采用方案 B。L4 摘要调用复用现有 `ChatProvider`，测试里继续使用 `FakeProvider`，避免在 compaction 模块里直接依赖 Anthropic SDK。

## 架构

新增 `my_agent/core/compaction.py`：

- `CompactionConfig`：集中存放 `max_messages`、`keep_recent_tool_results`、`tool_result_budget_bytes`、`persist_threshold_bytes`、`auto_compact_threshold_chars`、`max_auto_failures`、`max_reactive_retries`。
- `CompactionManager`：持有 `summary_provider`、工作目录、配置和失败计数，提供 `preprocess(messages)`、`compact_history(messages, focus="")`、`reactive_compact(messages)` 和 `is_prompt_too_long(exc)`。
- 纯函数：`tool_result_budget(...)`、`snip_compact(...)`、`micro_compact(...)`、`estimate_size(...)`、`message_has_tool_use(...)`、`is_tool_result_message(...)`。

新增 `my_agent/tools/compact.py`：

- `CompactTool` 是普通 registry tool，`name = "compact"`。
- 输入 schema 支持可选 `focus` 字符串。
- `run()` 不直接压缩历史，因为工具没有 `messages`。它返回 `ToolResult(content="<compact requested>")`，由 `AgentLoop` 在看到 `tool_call.name == "compact"` 时调用 manager。

修改 `my_agent/core/loop.py`：

- `AgentLoop.__init__()` 增加可选 `compaction: Optional[CompactionManager] = None`。
- 每次 `provider.create_message(...)` 前，如果有 compaction manager，先调用 `messages[:] = compaction.preprocess(messages)`。
- 捕获 provider 抛出的 prompt-too-long 类异常。如果 manager 存在且 reactive retry 未超限，则 `messages[:] = compaction.reactive_compact(messages)` 后重试；否则重新抛出。
- 工具执行阶段特殊处理 `compact`：先把 assistant 的 tool_use 保留在历史中，再调用 `compact_history` 摘要旧历史，最后追加一条对应 tool result，继续下一轮模型调用。

修改 `my_agent/cli.py`：

- 父代理注册 `CompactTool()`，默认工具数量从 8 变为 9。
- 创建一个独立 summary provider，使用同一个 model/base_url 和简短 summary system prompt。
- 创建 `CompactionManager(root=root, summary_provider=...)` 传入父 `AgentLoop`。
- 子代理工具列表保持 5 个基础工具，不包含 `compact`、`load_skill`、`task`、`todo_write`。

## 数据流

普通模型调用前：

1. 用户消息进入当前 `messages`。
2. `AgentLoop` 调用 `compaction.preprocess(messages)`。
3. `tool_result_budget` 先检查最近一条 user 消息里的 tool results，总量超过预算时把最大结果写到 `.task_outputs/tool-results/`，上下文中保留 `<persisted-output>` 标记和预览。
4. `snip_compact` 在消息数超过阈值时保留头部和尾部，并在中间插入 snipped placeholder，同时避免把 `assistant(tool_use)` 与后续 `user(tool_result)` 拆开。
5. `micro_compact` 把更旧的大 tool result 替换成占位符，保留最近 N 个完整结果。
6. 如果 `estimate_size(messages)` 超过自动压缩阈值，manager 写 transcript 并调用 summary provider，旧历史替换为一条 `[Compacted]` 摘要消息。
7. `AgentLoop` 调用主 provider。

手动 `compact` 工具：

1. 模型返回 `compact` tool call。
2. `AgentLoop` 识别该 tool call，不交给普通 registry 执行历史压缩。
3. manager 写 transcript 并调用 summary provider。
4. 旧历史替换为 `[Compacted]` 摘要消息。
5. `AgentLoop` 追加一条 `tool_result`，内容说明历史已压缩。

Reactive compact：

1. 主 provider 调用抛出 prompt-too-long 类异常。
2. 如果 retry 次数未超限，manager 写 transcript、生成摘要，并保留安全尾部若干消息。
3. `AgentLoop` 用 reactive compact 后的 `messages` 重试一次。
4. 再次失败则重新抛出原错误，不无限重试。

## 错误处理

- transcript 写入失败时，压缩应返回错误给调用方，而不是静默丢历史。
- summary provider 返回空文本时，使用明确占位 `(empty summary)`，避免生成空上下文。
- auto compact 连续失败达到阈值后，在本次 `AgentLoop.run()` 中跳过后续 auto compact，防止每轮都消耗额外模型调用。
- reactive compact 只重试一次，超过后重新抛出 provider 异常。
- 大工具结果落盘路径由 tool_use_id 派生前要做文件名清理，只允许安全字符，避免把任意 ID 写成路径。
- `snip_compact` 和 `reactive_compact` 都必须保护 tool_use/tool_result 成对关系。

## 测试策略

新增 `tests/test_compaction.py` 覆盖纯函数和 manager：

- `tool_result_budget` 把超预算的大 tool result 写到临时目录并替换为预览标记。
- `snip_compact` 裁剪中间消息，并保护 tool_use/tool_result 边界。
- `micro_compact` 只压缩旧的大 tool result，保留最近 N 个结果。
- `compact_history` 写 transcript 并通过 `FakeProvider` 生成摘要。
- `reactive_compact` 保留摘要和安全尾部。

扩展 `tests/test_agent_loop.py`：

- 每轮 provider 调用前会运行 preprocess。
- `compact` tool call 触发 manager compact，而不是普通文本工具结果。
- prompt-too-long 类异常触发一次 reactive compact 并重试。
- reactive retry 超限后异常重新抛出。

新增或扩展 CLI 测试：

- 默认父代理工具列表包含 `compact`，工具数为 9。
- `TaskTool.tools` 仍只包含 5 个基础工具，不包含 `compact`。

全量回归：

- 现有 S01-S07 测试必须继续通过。

## 验收标准

S08 完成时：

- 父代理默认工具包括 `compact`，总数为 9。
- 子代理不包含 `compact`。
- 三层零 API 预处理顺序为 `tool_result_budget` → `snip_compact` → `micro_compact`。
- 自动摘要和手动 `compact` 都通过 `ChatProvider`，不直接依赖 Anthropic SDK。
- prompt-too-long 类错误有一次 reactive compact 重试。
- `.transcripts/` 和 `.task_outputs/tool-results/` 的写入路径位于当前工作目录下。
- 全量 pytest 通过。
- README 记录 S08 能力和手动试用 prompt。
