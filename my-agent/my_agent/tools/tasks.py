import json
from dataclasses import asdict
from typing import Any

from my_agent.core.tasks import (
    InvalidTaskTransitionError,
    TaskBlockedError,
    TaskError,
    TaskManager,
    TaskNotFoundError,
)
from my_agent.tools.base import ToolResult


def _error_result(exc: Exception) -> ToolResult:
    return ToolResult(content=str(exc), is_error=True)


def _task_id(input_data: dict[str, Any]) -> str:
    value = input_data.get("task_id")
    if not isinstance(value, str) or not value.strip():
        raise TaskError("task_id is required")
    return value.strip()


class CreateTaskTool:
    name = "create_task"
    description = "Create a persistent task with optional blockedBy dependencies."
    input_schema = {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "description": {"type": "string"},
            "blockedBy": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["subject"],
    }

    def __init__(self, manager: TaskManager):
        self.manager = manager

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            task = self.manager.create_task(
                subject=input_data.get("subject", ""),
                description=input_data.get("description", ""),
                blockedBy=input_data.get("blockedBy"),
            )
        except TaskError as exc:
            return _error_result(exc)
        deps = (
            f" (blockedBy: {', '.join(task.blockedBy)})"
            if task.blockedBy
            else ""
        )
        return ToolResult(content=f"Created {task.id}: {task.subject}{deps}")


class ListTasksTool:
    name = "list_tasks"
    description = "List persistent tasks with status, owner, and dependencies."
    input_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def __init__(self, manager: TaskManager):
        self.manager = manager

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            tasks = self.manager.list_tasks()
        except TaskError as exc:
            return _error_result(exc)
        if not tasks:
            return ToolResult(content="No tasks. Use create_task to add some.")
        lines = []
        for task in tasks:
            owner = f" [{task.owner}]" if task.owner else ""
            deps = (
                f" (blockedBy: {', '.join(task.blockedBy)})"
                if task.blockedBy
                else ""
            )
            lines.append(f"- {task.id}: {task.subject} [{task.status}]{owner}{deps}")
        return ToolResult(content="\n".join(lines))


class GetTaskTool:
    name = "get_task"
    description = "Get full JSON details for a persistent task."
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}},
        "required": ["task_id"],
    }

    def __init__(self, manager: TaskManager):
        self.manager = manager

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            task = self.manager.get_task(_task_id(input_data))
        except (TaskError, TaskNotFoundError) as exc:
            return _error_result(exc)
        return ToolResult(
            content=json.dumps(asdict(task), indent=2, ensure_ascii=False)
        )


class ClaimTaskTool:
    name = "claim_task"
    description = "Claim a pending task after all blockedBy dependencies are complete."
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}},
        "required": ["task_id"],
    }

    def __init__(self, manager: TaskManager, owner: str = "agent"):
        self.manager = manager
        self.owner = owner

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            task = self.manager.claim_task(
                _task_id(input_data),
                owner=self.owner,
            )
        except TaskBlockedError as exc:
            return ToolResult(
                content=f"Blocked by: {', '.join(exc.blockers)}",
                is_error=True,
            )
        except (TaskError, InvalidTaskTransitionError, TaskNotFoundError) as exc:
            return _error_result(exc)
        return ToolResult(content=f"Claimed {task.id} ({task.subject})")


class CompleteTaskTool:
    name = "complete_task"
    description = "Complete an in-progress task and report newly unblocked tasks."
    input_schema = {
        "type": "object",
        "properties": {"task_id": {"type": "string"}},
        "required": ["task_id"],
    }

    def __init__(self, manager: TaskManager):
        self.manager = manager

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            task, unblocked = self.manager.complete_task(_task_id(input_data))
        except (TaskError, InvalidTaskTransitionError, TaskNotFoundError) as exc:
            return _error_result(exc)
        message = f"Completed {task.id} ({task.subject})"
        if unblocked:
            message += "\nUnblocked: " + ", ".join(
                task.subject for task in unblocked
            )
        return ToolResult(content=message)
