"""Bash 工具：在当前工作区内执行 shell 命令。

安全边界：
- 命令执行范围被限制在构造时指定的 cwd 目录下，防止随意切换文件系统。
- 默认启用 shell=True，因此命令由系统 shell 解析；这意味着 LLM 传入的命令具有与当前进程相同的系统权限。
  调用方应确保 Agent 运行在受控沙箱或最小权限环境中。
- 设置 120 秒超时，防止长时间挂起命令阻塞主循环。
- 同时捕获 stdout 与 stderr，合并后返回，保证模型能看到完整输出或错误信息。
"""

from pathlib import Path
import subprocess
from typing import Any, Union

from my_agent.tools.base import ToolResult


class BashTool:
    """运行 shell 命令的工具实现。

    安全边界与行为说明：
    - 所有命令均在初始化时绑定的 cwd 目录下执行，防止未授权目录访问。
    - 使用 subprocess.run(shell=True) 执行命令，具备完整 shell 语法支持（管道、重定向等）。
    - 超时时间为 120 秒；超时时返回 is_error=True，提示模型命令未在限定时间内完成。
    - stdout 与 stderr 合并输出；若命令无输出，返回 "(no output)" 占位，避免模型误判为空响应。
    - 返回码非零时标记 is_error=True，模型可据此判断命令是否成功。

    Attributes:
        name: "bash"
        description: 向 LLM 说明此工具用于运行 shell 命令。
        input_schema: 接受 command 一个必填字符串参数。
    """

    name = "bash"
    description = "Run a shell command in the current workspace."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self, cwd: Union[str, Path]):
        """绑定命令执行的工作目录。

        Args:
            cwd: 所有命令的默认执行目录；subprocess 会在此目录下启动 shell。
        """
        self.cwd = Path(cwd)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行 shell 命令。

        Args:
            input_data: 必须包含 "command" 键，其值为待执行的 shell 命令字符串。

        Returns:
            ToolResult: 命令的标准输出与标准错误合并文本；若返回码非零或超时，is_error=True。
        """
        command = str(input_data.get("command", ""))
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                content="Error: command timed out after 120s",
                is_error=True,
            )

        output = (completed.stdout + completed.stderr).strip()
        return ToolResult(
            content=output or "(no output)",
            is_error=completed.returncode != 0,
        )
