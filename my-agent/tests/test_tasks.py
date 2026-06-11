import json

import pytest

from my_agent.core.tasks import (
    InvalidTaskTransitionError,
    TaskBlockedError,
    TaskError,
    TaskManager,
    TaskNotFoundError,
)


def make_manager(tmp_path):
    ids = iter([
        "task_1000_0001",
        "task_1000_0002",
        "task_1000_0003",
        "task_1000_0004",
    ])
    return TaskManager(root=tmp_path, id_factory=lambda: next(ids))


def test_create_task_persists_and_reloads_record(tmp_path):
    manager = make_manager(tmp_path)

    task = manager.create_task(
        subject="Create database schema",
        description="Add users table.",
        blockedBy=["task_existing"],
    )

    assert task.id == "task_1000_0001"
    assert task.subject == "Create database schema"
    assert task.description == "Add users table."
    assert task.status == "pending"
    assert task.owner is None
    assert task.blockedBy == ["task_existing"]
    assert (tmp_path / ".tasks" / "task_1000_0001.json").exists()
    assert manager.get_task("task_1000_0001") == task


def test_create_task_rejects_empty_subject_and_invalid_dependencies(tmp_path):
    manager = make_manager(tmp_path)

    with pytest.raises(TaskError, match="subject is required"):
        manager.create_task(" ")

    with pytest.raises(TaskError, match="blockedBy must be a list of strings"):
        manager.create_task("Bad deps", blockedBy="task_1")

    with pytest.raises(TaskError, match="blockedBy must be a list of strings"):
        manager.create_task("Bad deps", blockedBy=["task_1", 42])


def test_list_tasks_is_sorted_and_ignores_unrelated_files(tmp_path):
    manager = make_manager(tmp_path)
    second = manager.create_task("Second")
    first = manager.create_task("First")
    (tmp_path / ".tasks" / "notes.txt").write_text("ignore me", encoding="utf-8")

    listed = manager.list_tasks()

    assert [task.id for task in listed] == [second.id, first.id]
    assert [task.subject for task in listed] == ["Second", "First"]


def test_get_task_raises_for_missing_task(tmp_path):
    manager = make_manager(tmp_path)

    with pytest.raises(TaskNotFoundError, match="Task task_missing not found"):
        manager.get_task("task_missing")


def test_missing_dependency_blocks_claim(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("API endpoints", blockedBy=["task_missing"])

    assert manager.can_start(task.id) is False
    assert manager.blocking_dependencies(task.id) == ["task_missing"]

    with pytest.raises(TaskBlockedError) as exc_info:
        manager.claim_task(task.id)

    assert exc_info.value.blockers == ["task_missing"]
    assert manager.get_task(task.id).status == "pending"


def test_claim_waits_for_dependencies_to_complete(tmp_path):
    manager = make_manager(tmp_path)
    schema = manager.create_task("Schema")
    api = manager.create_task("API", blockedBy=[schema.id])

    with pytest.raises(TaskBlockedError) as exc_info:
        manager.claim_task(api.id, owner="agent")
    assert exc_info.value.blockers == [schema.id]

    claimed_schema = manager.claim_task(schema.id, owner="agent")
    assert claimed_schema.status == "in_progress"
    manager.complete_task(schema.id)

    claimed_api = manager.claim_task(api.id, owner="agent")

    assert claimed_api.status == "in_progress"
    assert claimed_api.owner == "agent"
    assert manager.get_task(api.id).owner == "agent"


def test_claim_rejects_non_pending_tasks(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("Schema")
    manager.claim_task(task.id, owner="agent")

    with pytest.raises(InvalidTaskTransitionError, match="is in_progress, cannot claim"):
        manager.claim_task(task.id, owner="other")


def test_complete_requires_in_progress_and_reports_unblocked_tasks(tmp_path):
    manager = make_manager(tmp_path)
    schema = manager.create_task("Schema")
    api = manager.create_task("API", blockedBy=[schema.id])
    docs = manager.create_task("Docs", blockedBy=[schema.id])

    with pytest.raises(InvalidTaskTransitionError, match="is pending, cannot complete"):
        manager.complete_task(schema.id)

    manager.claim_task(schema.id, owner="agent")
    completed, unblocked = manager.complete_task(schema.id)

    assert completed.status == "completed"
    assert [task.subject for task in unblocked] == ["API", "Docs"]
    assert manager.can_start(api.id) is True
    assert manager.can_start(docs.id) is True


def test_corrupt_task_json_raises_task_error(tmp_path):
    tasks_dir = tmp_path / ".tasks"
    tasks_dir.mkdir()
    (tasks_dir / "task_bad.json").write_text("{bad json", encoding="utf-8")
    manager = make_manager(tmp_path)

    with pytest.raises(TaskError, match="Could not load task task_bad"):
        manager.get_task("task_bad")


def test_task_id_rejects_path_traversal(tmp_path):
    manager = make_manager(tmp_path)
    manager.create_task("Schema")
    outside = tmp_path / "task_secret.json"
    outside.write_text(
        json.dumps({
            "id": "task_secret",
            "subject": "Secret",
            "description": "",
            "status": "pending",
            "owner": None,
            "blockedBy": [],
        }),
        encoding="utf-8",
    )

    with pytest.raises(TaskError, match="Invalid task id"):
        manager.get_task("../task_secret")


def test_saved_json_uses_tutorial_field_names(tmp_path):
    manager = make_manager(tmp_path)
    task = manager.create_task("Schema", blockedBy=["task_dep"])

    data = json.loads((tmp_path / ".tasks" / f"{task.id}.json").read_text())

    assert sorted(data) == [
        "blockedBy",
        "description",
        "id",
        "owner",
        "status",
        "subject",
    ]
