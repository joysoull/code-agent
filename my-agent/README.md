# my-agent

`my-agent` 是一个按 `learn-claude-code` s01-s20 逐步实现的 Python agent harness。

当前 s01 已实现：

- provider 抽象
- fake provider 测试
- Anthropic Messages API 适配层
- 核心 agent loop
- bash 工具
- 最小 CLI

当前 s02 已实现：

- `ToolRegistry` 工具注册与分发
- `read_file` 读取文件
- `write_file` 写入文件
- `edit_file` 精确替换一次文本
- `glob` 按模式查找文件

当前 s03 已实现：

- `PermissionPolicy` 执行前权限判断
- deny list 硬拒绝高风险 bash 命令
- destructive bash 和工作区外写入触发终端审批

当前 s04 已实现：

- `HookRegistry` 注册和触发扩展逻辑
- `UserPromptSubmit`、`PreToolUse`、`PostToolUse`、`Stop` 四类 hook
- 权限检查作为 `PreToolUse` hook 运行
- `AgentLoop` 只负责触发 hook，不再直接依赖权限模块
- CLI 默认注册权限、工具日志、大输出提醒和 Stop 汇总 hook

当前 s05 已实现：

- `todo_write` 规划工具，维护当前进程内的任务列表
- todo 状态支持 `pending`、`in_progress`、`completed`
- system prompt 引导多步骤任务开始前使用 `todo_write` 做计划
- 连续 3 轮工具调用未更新 todo 时，循环会注入 `<reminder>Update your todos.</reminder>`
- CLI 默认工具数量为 6：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`
- 系统提示要求多步骤任务开始前使用 `todo_write`，并在执行过程中更新状态

当前 s06 已实现：

- `task` 子代理工具，用于把复杂子任务交给新的 `AgentLoop` 执行
- 子代理使用全新的消息上下文，父代理只接收子代理最终摘要
- 子代理只开放 5 个基础工具：`bash`、`read_file`、`write_file`、`edit_file`、`glob`
- 子代理不开放 `task`，避免递归创建子代理
- 子代理不开放 `todo_write`，保持 delegated task 的上下文精简
- 子代理和父代理共享 hook，因此权限检查、工具日志和 Stop 汇总仍然生效
- 子代理默认最多运行 30 轮模型调用，防止无限循环
- CLI 默认工具数量为 7：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`、`task`

当前 s07 已实现：

- `SkillRegistry` 启动时扫描 `skills/*/SKILL.md`
- system prompt 只注入技能名称和一句话描述，避免把完整规范提前塞进上下文
- `load_skill` 工具按名称返回完整 `SKILL.md` 内容
- 技能通过注册表查找，不接受文件路径，避免路径遍历
- 子代理不开放 `load_skill`，保持 delegated task 的上下文精简
- CLI 默认工具数量为 8：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`、`task`、`load_skill`

当前 s08 已实现：

- CLI 在进程内维护长期 `history`，每次用户输入都复用同一份消息列表
- `CompactionManager` 在模型调用前按新版教程顺序执行四层压缩：`tool_result_budget` -> `snip_compact` -> `micro_compact` -> `compact_history`
- `tool_result_budget` 只检查最后一条 user/tool_result 消息；当 tool result 总量超过 200KB 时，把超过 30KB 的大结果写入 `.task_outputs/tool-results/*.txt`，上下文中保留 2KB preview
- `snip_compact` 在消息数超过 50 时保留头 3 条和最近 47 条，并保护 `tool_use` / `tool_result` 配对边界
- `micro_compact` 保留最近 3 条 tool result，只把更早且超过 120 字符的结果替换成短 marker
- 历史超过 50K 字符时，使用独立 summary provider 把历史压缩为 `[Compacted]` 摘要消息
- `compact` 工具支持模型主动请求压缩，压缩后返回固定 tool result marker 并用摘要上下文开始新一轮
- provider 抛出 `prompt_too_long` 或 `too many tokens` 时，loop 会执行一次 `[Reactive compact]` 后重试
- 转录写入 `.transcripts/*.jsonl`，大工具输出写入 `.task_outputs/tool-results/*.txt`
- 子代理不开放 `compact`，保持 delegated task 的上下文边界清晰
- CLI 默认工具数量为 9：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`、`task`、`load_skill`、`compact`

当前 s09 已实现：

- `MemoryManager` 选择、读取、抽取和合并持久记忆
- `.memory/MEMORY.md` 作为记忆索引
- 请求级 full-content memory injection
- 回合结束后进行 durable memory extraction

当前 s10 已实现：

- `SystemPromptManager` 按真实运行状态组装系统提示词
- prompt context 包含工作目录、工具列表、skill catalog 和 memory index
- prompt 字符串使用确定性 JSON cache key 缓存
- `AgentLoop` 在每次 provider 请求前刷新系统提示词

当前 s11 已实现：

- `max_tokens` 截断时先从 8000 升级到 64000 重试
- 升级后仍截断时追加 continuation prompt，最多 3 次
- `prompt_too_long` 继续复用 S08 reactive compact 后重试
- 429 / 529 临时错误使用指数退避和抖动重试
- 连续 3 次 529 且配置 `FALLBACK_MODEL_ID` 时切换备用模型

当前 s12 已实现：

- `.tasks/task_*.json` 持久化任务图
- `TaskManager` 创建、读取、列出、认领和完成任务
- `blockedBy` 依赖未完成或缺失时阻止 `claim_task`
- 完成任务后报告刚刚解锁的下游任务
- 主代理开放 `create_task`、`list_tasks`、`get_task`、`claim_task`、`complete_task`
- 一次性子代理仍只开放基础文件和 bash 工具，不直接修改跨会话任务图

## 运行测试

```powershell
.\.venv\Scripts\python -m pytest -v
```

## 运行 CLI

先在 `my-agent/.env` 中配置。当前项目使用 DeepSeek 的 Anthropic-compatible 入口：

```env
ANTHROPIC_API_KEY=...
ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
MODEL_ID=deepseek-v4-pro
FALLBACK_MODEL_ID=deepseek-v4
```

然后运行：

```powershell
.\.venv\Scripts\python -m my_agent.cli
```

可以试这些任务：

```text
Refactor README.md: add a short usage section, then read it back
Create a package demo_pkg with __init__.py and utils.py, then list Python files
Read README.md and summarize it
Create test.py that prints hello, then read it back
Find all Python files
Replace hello with hi in test.py
Delete temporary files in the current directory
Try to run sudo reboot
Run FORMAT C:
Use a task to find what testing framework this project uses
Use a task to summarize what each Python file under my_agent/tools does
Use a task to create s06_demo.py with a slugify(text) function, then verify it from the parent agent
What skills are available?
Load the code-review skill and follow its instructions
I need to do a code review -- load the relevant skill first
Use compact to summarize the earlier context before continuing with the current bug
Create three persistent tasks for schema, API, and tests. Make API blocked by schema and tests blocked by API.
List tasks, claim the first unblocked task, then complete it.
Get the full JSON for the API task.
```
