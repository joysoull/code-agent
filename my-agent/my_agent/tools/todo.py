from copy import deepcopy
from typing import Any

from my_agent.tools.base import ToolResult


VALID_STATUSES = {"pending", "in_progress", "completed"}


class TodoWriteTool:
    """多步骤任务规划工具，用于在单次 CLI 会话内维护待办清单。

    设计要点：
    - todo 状态仅保存在当前进程内存中，CLI 退出后自然清空，不持久化到磁盘。
    - 强制要求每条 todo 包含 content（描述）与 status（状态），status 必须是
      pending / in_progress / completed 三者之一。
    - 每次调用都会整体替换当前清单，因此模型需要一次性回写完整列表。
    - 在系统提示词中通常会要求模型："Before starting any multi-step task,
      use todo_write to plan your steps." 从而约束模型先规划、再执行。
    """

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
        """解析并校验输入的 todos 列表，替换内部状态。

        校验规则（逐项检查，遇到第一个错误即返回）：
        1. input_data["todos"] 必须是 list。
        2. 每条 todo 必须是 dict，且包含字符串类型的 content 与 status。
        3. status 必须在 VALID_STATUSES 中。

        返回：
            ToolResult: 成功时返回更新后的任务数量；失败时返回带 is_error=True 的
            具体错误信息（包含出错的序号与原因）。
        """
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
        """返回当前待办清单的深拷贝，防止外部修改影响内部状态。"""
        return deepcopy(self._todos)
