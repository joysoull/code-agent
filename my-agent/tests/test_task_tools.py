import json

from my_agent.core.tasks import TaskManager
from my_agent.tools.tasks import (
    ClaimTaskTool,
    CompleteTaskTool,
    CreateTaskTool,
    GetTaskTool,
    ListTasksTool,
)


def make_manager(tmp_path):
    ids = iter([
        "task_1000_0001",
        "task_1000_0002",
        "task_1000_0003",
    ])
    return TaskManager(root=tmp_path, id_factory=lambda: next(ids))


def test_create_task_tool_creates_task_with_dependencies(tmp_path):
    manager = make_manager(tmp_path)
    tool = CreateTaskTool(manager)

    result = tool.run({
        "subject": "Write API",
        "description": "Implement endpoints.",
        "blockedBy": ["task_schema"],
    })

    assert result.is_error is False
    assert result.content == "Created task_1000_0001: Write API (blockedBy: task_schema)"
    assert manager.get_task("task_1000_0001").blockedBy == ["task_schema"]


def test_create_task_tool_rejects_invalid_input(tmp_path):
    tool = CreateTaskTool(make_manager(tmp_path))

    result = tool.run({"subject": ""})

    assert result.is_error is True
    assert "subject is required" in result.content


def test_list_tasks_tool_reports_empty_and_populated_board(tmp_path):
    manager = make_manager(tmp_path)
    tool = ListTasksTool(manager)

    empty = tool.run({})
    assert empty.content == "No tasks. Use create_task to add some."

    first = manager.create_task("Schema")
    second = manager.create_task("API", blockedBy=[first.id])
    manager.claim_task(first.id, owner="agent")

    result = tool.run({})

    assert result.is_error is False
    assert result.content.splitlines() == [
        f"- {first.id}: Schema [in_progress] [agent]",
        f"- {second.id}: API [pending] (blockedBy: {first.id})",
    ]


def test_get_task_tool_returns_json(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("Schema", description="Create tables.")
    tool = GetTaskTool(manager)

    result = tool.run({"task_id": task.id})

    assert result.is_error is False
    data = json.loads(result.content)
    assert data["id"] == task.id
    assert data["subject"] == "Schema"
    assert data["description"] == "Create tables."


def test_get_task_tool_returns_error_for_missing_task(tmp_path):
    tool = GetTaskTool(make_manager(tmp_path))

    result = tool.run({"task_id": "task_missing"})

    assert result.is_error is True
    assert "Task task_missing not found" in result.content


def test_claim_task_tool_claims_unblocked_task(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("Schema")
    tool = ClaimTaskTool(manager)

    result = tool.run({"task_id": task.id})

    assert result.is_error is False
    assert result.content == f"Claimed {task.id} (Schema)"
    assert manager.get_task(task.id).status == "in_progress"
    assert manager.get_task(task.id).owner == "agent"


def test_claim_task_tool_reports_blockers(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("API", blockedBy=["task_schema"])
    tool = ClaimTaskTool(manager)

    result = tool.run({"task_id": task.id})

    assert result.is_error is True
    assert result.content == "Blocked by: task_schema"


def test_complete_task_tool_completes_and_reports_unblocked(tmp_path):
    manager = make_manager(tmp_path)
    schema = manager.create_task("Schema")
    api = manager.create_task("API", blockedBy=[schema.id])
    docs = manager.create_task("Docs", blockedBy=[schema.id])
    manager.claim_task(schema.id, owner="agent")
    tool = CompleteTaskTool(manager)

    result = tool.run({"task_id": schema.id})

    assert result.is_error is False
    assert result.content == (
        f"Completed {schema.id} (Schema)\n"
        "Unblocked: API, Docs"
    )
    assert manager.get_task(schema.id).status == "completed"
    assert manager.can_start(api.id) is True
    assert manager.can_start(docs.id) is True


def test_complete_task_tool_rejects_pending_task(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("Schema")
    tool = CompleteTaskTool(manager)

    result = tool.run({"task_id": task.id})

    assert result.is_error is True
    assert "cannot complete" in result.content
