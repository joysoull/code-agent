# my-agent

`my-agent` 是一个按 `learn-claude-code` s01-s20 逐步实现的 Python agent harness。

当前 s01 已实现：

- provider 抽象
- fake provider 测试
- Anthropic Messages API 适配层
- 核心 agent loop
- bash 工具
- 最小 CLI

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
```

然后运行：

```powershell
.\.venv\Scripts\python -m my_agent.cli
```
