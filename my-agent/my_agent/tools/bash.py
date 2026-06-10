from pathlib import Path
import subprocess
from typing import Any, Union

from my_agent.tools.base import ToolResult


class BashTool:
    name = "bash"
    description = "Run a shell command in the current workspace."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self, cwd: Union[str, Path]):
        self.cwd = Path(cwd)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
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
