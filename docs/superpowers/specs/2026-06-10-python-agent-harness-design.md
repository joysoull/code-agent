# Python Agent Harness 设计说明

日期：2026-06-10

## 目标

在 `D:\ai-project\code-agent\my-agent` 中逐步实现一个功能完整的 Python agent harness。它不是一次性的教程练习，而是一个会随着 `learn-claude-code` 的 s01 到 s20 持续演进的真实项目。

第一版从 s01 开始，只实现最小可运行核心：agent loop、provider 抽象、Anthropic provider、bash 工具、CLI 入口和基础测试。后续章节在同一个项目结构里继续加入工具系统、权限、hooks、todo、subagent、skill、上下文压缩、memory、task system、background tasks、MCP 等能力。

## 技术选择

- 语言：Python。
- 模型接口：先定义 provider 抽象，再实现 Anthropic Messages API provider。
- 测试策略：核心 loop 使用 fake provider 测试，不依赖真实 API、网络或模型随机行为。
- 源码对照：参考 `claude-code` 的生产级结构，但先实现清晰、可理解、可演进的 Python 版本。

## 第一版目录

```text
my-agent/
  pyproject.toml
  README.md
  my_agent/
    __init__.py
    cli.py
    core/
      __init__.py
      loop.py
      messages.py
    providers/
      __init__.py
      base.py
      anthropic.py
      fake.py
    tools/
      __init__.py
      base.py
      bash.py
  tests/
    test_agent_loop.py
    test_bash_tool.py
```

## 核心模块

### `my_agent/core/loop.py`

负责 s01 的核心循环：

1. 接收用户消息并放入 `messages`。
2. 调用 provider。
3. 如果 provider 返回 tool call，就执行对应工具。
4. 把 tool result 追加回 `messages`。
5. 继续循环，直到模型返回最终文本。

它对照 `claude-code/src/query.ts`，但第一版不会实现流式响应、并发工具执行、压缩恢复和多退出路径。

### `my_agent/providers/base.py`

定义统一 provider 接口，让 agent loop 不绑定具体模型厂商。第一版至少需要：

- `create_message(messages, tools) -> ModelResponse`
- `ModelResponse.content`
- `ModelResponse.tool_calls`
- `ModelResponse.final_text`

后续 OpenAI-compatible、Gemini、本地模型都通过这个接口接入。

### `my_agent/providers/anthropic.py`

负责把内部 message/tool 结构转换为 Anthropic Messages API 所需格式，并把 Anthropic 的 `tool_use` 响应转换回内部 `ToolCall`。

它对照 `claude-code/src/services/api/claude.ts`，但第一版只保留非流式最小实现。

### `my_agent/tools/base.py`

定义工具接口：

- `name`
- `description`
- `input_schema`
- `run(input_data)`

后续 s02 会在此基础上加入 registry 和多工具 dispatch。

### `my_agent/tools/bash.py`

第一版唯一工具。负责执行 shell 命令，返回 stdout/stderr。s01 只做最小危险命令拦截，完整权限系统留给 s03。

## 中文注释约定

代码中需要加入合适、必要的中文注释，但避免把每一行都解释一遍。注释主要用于：

- 标明核心 agent loop 的关键阶段。
- 解释 provider 抽象和具体 API 格式之间的转换边界。
- 说明 bash 工具里的安全限制为什么只是 s01 的临时保护。
- 标出后续章节会扩展的位置，例如 s02 工具注册、s03 权限、s04 hooks。

不写空泛注释，例如“给变量赋值”“调用函数”。注释应该帮助读者理解设计意图。

## s01 范围

s01 必须完成：

- 可以通过 CLI 输入任务。
- agent loop 能调用 provider。
- provider 可以返回一个 bash tool call。
- bash tool 执行后，结果会作为 tool result 回到 messages。
- loop 能继续调用 provider 并输出最终文本。
- fake provider 测试覆盖完整 loop。
- bash tool 测试覆盖正常输出和危险命令拦截。

s01 暂不实现：

- 多工具 registry。
- 权限审批 UI。
- hooks。
- todo list。
- subagent。
- skill loading。
- context compact。
- memory。
- background tasks。
- MCP。

## 测试设计

第一批测试遵循 TDD：

1. 先写 `test_agent_loop.py`，用 fake provider 模拟“先请求 bash，再返回最终文本”。
2. 先看测试失败，确认失败原因是功能未实现。
3. 再写最小 `loop.py`、`base.py`、`fake.py` 和 bash tool 让测试通过。
4. 再补 `test_bash_tool.py`，验证命令输出和危险命令拦截。

真实 Anthropic provider 可以通过 CLI 手动验证，但核心正确性不依赖真实 API。

## 后续演进

后续章节按同一个项目继续增加能力：

- s02：工具 registry、多个工具、dispatch map。
- s03：权限规则和审批结果。
- s04：pre/post tool hooks。
- s05：todo 状态和计划工具。
- s06：subagent 和上下文隔离。
- s07：skill manifest 和按需加载。
- s08：上下文压缩。
- s09：memory 选择、提取、整理。
- s10：system prompt 运行时组装。
- s11：错误恢复和重试策略。
- s12-s18：任务系统、后台任务、团队协作和 worktree 隔离。
- s19：MCP 外部工具接入。
- s20：整合完整 harness。

## 验收标准

s01 完成时：

- `pytest` 可以通过。
- CLI 可以启动。
- 在配置 Anthropic 环境变量后，可以进行一次真实模型调用。
- 代码中有必要中文注释，且注释解释设计意图而不是重复代码表面含义。
- 架构能自然承接 s02，而不需要推倒重写。
