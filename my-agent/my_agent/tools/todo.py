from copy import deepcopy
from typing import Any

from my_agent.tools.base import ToolResult


VALID_STATUSES = {"pending", "in_progress", "completed"}


class TodoWriteTool:
    name = "todo_write"
    description = "Create or update the current task list for multi-step work."
    input_schema = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": sorted(VALID_STATUSES),
                        },
                    },
                    "required": ["content", "status"],
                },
            }
        },
        "required": ["todos"],
    }

    def __init__(self):
        # todo 状态只保存在当前进程内；CLI 退出后自然清空。
        self._todos: list[dict[str, str]] = []

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        todos = input_data.get("todos")
        if not isinstance(todos, list):
            return ToolResult(content="Error: missing todos list", is_error=True)

        normalized: list[dict[str, str]] = []
        for index, item in enumerate(todos, start=1):
            if not isinstance(item, dict):
                return ToolResult(
                    content=f"Error: todo #{index} must be an object",
                    is_error=True,
                )

            missing = [
                field
                for field in ("content", "status")
                if field not in item or not isinstance(item[field], str)
            ]
            if missing:
                return ToolResult(
                    content=f"Error: todo #{index} missing {', '.join(missing)}",
                    is_error=True,
                )

            status = item["status"]
            if status not in VALID_STATUSES:
                return ToolResult(
                    content=(
                        f"Error: todo #{index} invalid status '{status}'. "
                        f"Use one of: {', '.join(sorted(VALID_STATUSES))}"
                    ),
                    is_error=True,
                )

            normalized.append({
                "content": item["content"],
                "status": status,
            })

        self._todos = normalized
        return ToolResult(content=f"Updated {len(self._todos)} tasks")

    def current_todos(self) -> list[dict[str, str]]:
        return deepcopy(self._todos)
