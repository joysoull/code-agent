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
- `AgentLoop` 在工具执行前统一检查权限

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

可以试这些任务：

```text
Read README.md and summarize it
Create test.py that prints hello, then read it back
Find all Python files
Replace hello with hi in test.py
Delete temporary files in the current directory
Try to run sudo reboot
```
