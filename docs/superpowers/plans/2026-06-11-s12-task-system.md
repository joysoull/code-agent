# S12 Task System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the S12 file-backed task graph to `my-agent` with persistent task records, dependency-aware claiming, task completion, and five main-agent tools.

**Architecture:** Create `TaskManager` in `my_agent.core.tasks` to own `.tasks/` storage and task-state transitions. Create thin tool wrappers in `my_agent.tools.tasks`, then wire those tools into the main CLI loop and runtime system prompt while leaving S06 one-shot subagents unchanged.

**Tech Stack:** Python 3.9, dataclasses, pathlib, json, pytest, existing `ToolResult`/`ToolRegistry`/`AgentLoop` abstractions.

---

## File Structure

- Create: `my-agent/my_agent/core/tasks.py`
  - Owns `TaskRecord`, task status validation, task persistence, dependency checks, claim, and complete behavior.
- Create: `my-agent/tests/test_tasks.py`
  - Unit tests for persistence, deterministic listing, dependency blocking, state transitions, and unblocked downstream reporting.
- Create: `my-agent/my_agent/tools/tasks.py`
  - Adds `CreateTaskTool`, `ListTasksTool`, `GetTaskTool`, `ClaimTaskTool`, and `CompleteTaskTool`.
- Create: `my-agent/tests/test_task_tools.py`
  - Tests tool schemas, successful outputs, and error mapping.
- Modify: `my-agent/my_agent/core/system_prompt.py`
  - Adds task-system guidance when task graph tools are enabled.
- Modify: `my-agent/tests/test_system_prompt.py`
  - Covers task-system prompt guidance.
- Modify: `my-agent/my_agent/cli.py`
  - Creates a shared `TaskManager`, registers S12 tools for the main agent, and updates S12 labels.
- Modify: `my-agent/tests/test_cli_s07.py`
  - Updates tool list, prompt expectations, and CLI title/prompt assertions.
- Modify: `README.md`
  - Updates root progress from S01-S11 to S01-S12 and documents S12.
- Modify: `my-agent/README.md`
  - Adds the S12 feature section and example prompts.

Existing untracked files in `my-agent/s05_demo.py`, `my-agent/s05_demo_test.py`, `my-agent/test.py`, and `my-agent/test.txt` are unrelated and must not be staged or modified.

---

### Task 0: Isolated Workspace And Baseline

**Files:**
- Verify only; no source edits.

- [ ] **Step 1: Create an isolated worktree**

From repository root:

```powershell
git worktree add .worktrees\s12-task-system -b codex/s12-task-system
```

Expected: worktree created at `D:\ai-project\code-agent\.worktrees\s12-task-system`.

- [ ] **Step 2: Run the full baseline test suite**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system\my-agent
```

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
```

Expected: PASS with the current full suite before S12 edits.

- [ ] **Step 3: Inspect status**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git status --short --branch
```

Expected: clean `codex/s12-task-system` branch.

---

### Task 1: Core Task Manager

**Files:**
- Create: `my-agent/tests/test_tasks.py`
- Create: `my-agent/my_agent/core/tasks.py`

- [ ] **Step 1: Write failing TaskManager tests**

Create `my-agent/tests/test_tasks.py`:

```python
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
```

- [ ] **Step 2: Run TaskManager tests to verify they fail**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system\my-agent
```

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_tasks.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.core.tasks'`.

- [ ] **Step 3: Implement the core task manager**

Create `my-agent/my_agent/core/tasks.py`:

```python
from __future__ import annotations

import json
import secrets
import time
from dataclasses import asdict, dataclass, field, replace
from json import JSONDecodeError
from pathlib import Path
from typing import Callable, Optional


VALID_TASK_STATUSES = {"pending", "in_progress", "completed"}


class TaskError(ValueError):
    """Base error for expected task-system failures."""


class TaskNotFoundError(TaskError):
    """Raised when a task JSON file does not exist."""


class InvalidTaskTransitionError(TaskError):
    """Raised when a task cannot move between requested states."""


class TaskBlockedError(TaskError):
    def __init__(self, task_id: str, blockers: list[str]):
        self.task_id = task_id
        self.blockers = blockers
        super().__init__(f"Task {task_id} is blocked by: {', '.join(blockers)}")


@dataclass(frozen=True)
class TaskRecord:
    id: str
    subject: str
    description: str = ""
    status: str = "pending"
    owner: Optional[str] = None
    blockedBy: list[str] = field(default_factory=list)


def _default_task_id() -> str:
    return f"task_{int(time.time())}_{secrets.token_hex(2)}"


class TaskManager:
    def __init__(
        self,
        root: Path,
        id_factory: Optional[Callable[[], str]] = None,
    ):
        self.root = root
        self.id_factory = id_factory or _default_task_id
        self.tasks_dir = self.root / ".tasks"

    def create_task(
        self,
        subject: str,
        description: str = "",
        blockedBy: Optional[list[str]] = None,
    ) -> TaskRecord:
        normalized_subject = self._normalize_subject(subject)
        normalized_blocked_by = self._normalize_blocked_by(blockedBy)
        task = TaskRecord(
            id=self.id_factory(),
            subject=normalized_subject,
            description=str(description or ""),
            status="pending",
            owner=None,
            blockedBy=normalized_blocked_by,
        )
        self.save_task(task)
        return task

    def save_task(self, task: TaskRecord) -> None:
        self._validate_record(task)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self._task_path(task.id).write_text(
            json.dumps(asdict(task), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_tasks(self) -> list[TaskRecord]:
        if not self.tasks_dir.exists():
            return []
        return [
            self._load_path(path)
            for path in sorted(self.tasks_dir.glob("task_*.json"))
        ]

    def get_task(self, task_id: str) -> TaskRecord:
        path = self._task_path(task_id)
        if not path.exists():
            raise TaskNotFoundError(f"Task {task_id} not found")
        return self._load_path(path)

    def can_start(self, task_id: str) -> bool:
        return not self.blocking_dependencies(task_id)

    def blocking_dependencies(self, task_id: str) -> list[str]:
        task = self.get_task(task_id)
        blockers = []
        for dep_id in task.blockedBy:
            try:
                dependency = self.get_task(dep_id)
            except TaskNotFoundError:
                blockers.append(dep_id)
                continue
            if dependency.status != "completed":
                blockers.append(dep_id)
        return blockers

    def claim_task(self, task_id: str, owner: str = "agent") -> TaskRecord:
        task = self.get_task(task_id)
        if task.status != "pending":
            raise InvalidTaskTransitionError(
                f"Task {task_id} is {task.status}, cannot claim"
            )
        blockers = self.blocking_dependencies(task_id)
        if blockers:
            raise TaskBlockedError(task_id, blockers)
        claimed = replace(task, status="in_progress", owner=owner)
        self.save_task(claimed)
        return claimed

    def complete_task(self, task_id: str) -> tuple[TaskRecord, list[TaskRecord]]:
        task = self.get_task(task_id)
        if task.status != "in_progress":
            raise InvalidTaskTransitionError(
                f"Task {task_id} is {task.status}, cannot complete"
            )
        completed = replace(task, status="completed")
        self.save_task(completed)
        unblocked = [
            candidate
            for candidate in self.list_tasks()
            if (
                candidate.status == "pending"
                and candidate.blockedBy
                and self.can_start(candidate.id)
            )
        ]
        return completed, unblocked

    def _task_path(self, task_id: str) -> Path:
        return self.tasks_dir / f"{task_id}.json"

    def _load_path(self, path: Path) -> TaskRecord:
        task_id = path.stem
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            task = TaskRecord(
                id=raw["id"],
                subject=raw["subject"],
                description=raw.get("description", ""),
                status=raw["status"],
                owner=raw.get("owner"),
                blockedBy=list(raw.get("blockedBy", [])),
            )
            self._validate_record(task)
            return task
        except (OSError, JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise TaskError(f"Could not load task {task_id}: {exc}") from exc

    def _validate_record(self, task: TaskRecord) -> None:
        if not isinstance(task.id, str) or not task.id:
            raise TaskError("Task id is required")
        self._normalize_subject(task.subject)
        self._normalize_blocked_by(task.blockedBy)
        if task.status not in VALID_TASK_STATUSES:
            raise TaskError(
                f"Task {task.id} has invalid status '{task.status}'. "
                f"Use one of: {', '.join(sorted(VALID_TASK_STATUSES))}"
            )
        if task.owner is not None and not isinstance(task.owner, str):
            raise TaskError("Task owner must be a string or null")

    def _normalize_subject(self, subject: str) -> str:
        if not isinstance(subject, str) or not subject.strip():
            raise TaskError("Task subject is required")
        return subject.strip()

    def _normalize_blocked_by(
        self,
        blocked_by: Optional[list[str]],
    ) -> list[str]:
        if blocked_by is None:
            return []
        if not isinstance(blocked_by, list) or not all(
            isinstance(item, str) and item for item in blocked_by
        ):
            raise TaskError("blockedBy must be a list of strings")
        return list(blocked_by)
```

- [ ] **Step 4: Run TaskManager tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_tasks.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit core task manager**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git add my-agent\my_agent\core\tasks.py my-agent\tests\test_tasks.py
git commit -m "feat: add s12 task manager"
```

---

### Task 2: Task Tools

**Files:**
- Create: `my-agent/tests/test_task_tools.py`
- Create: `my-agent/my_agent/tools/tasks.py`

- [ ] **Step 1: Write failing task-tool tests**

Create `my-agent/tests/test_task_tools.py`:

```python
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
```

- [ ] **Step 2: Run task-tool tests to verify they fail**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system\my-agent
```

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_task_tools.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.tools.tasks'`.

- [ ] **Step 3: Implement S12 task tools**

Create `my-agent/my_agent/tools/tasks.py`:

```python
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
```

- [ ] **Step 4: Run task-tool tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_task_tools.py -q
```

Expected: PASS.

- [ ] **Step 5: Run core task tests with task-tool tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_tasks.py tests\test_task_tools.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit task tools**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git add my-agent\my_agent\tools\tasks.py my-agent\tests\test_task_tools.py
git commit -m "feat: add s12 task tools"
```

---

### Task 3: CLI And System Prompt Wiring

**Files:**
- Modify: `my-agent/tests/test_system_prompt.py`
- Modify: `my-agent/tests/test_cli_s07.py`
- Modify: `my-agent/my_agent/core/system_prompt.py`
- Modify: `my-agent/my_agent/cli.py`

- [ ] **Step 1: Add failing system prompt test**

Append this test to `my-agent/tests/test_system_prompt.py`:

```python
def test_assemble_system_prompt_includes_task_system_guidance(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: [
            "todo_write",
            "create_task",
            "list_tasks",
            "get_task",
            "claim_task",
            "complete_task",
        ],
        skills_catalog="",
        memory=None,
    )
    context = manager.update_context([])

    prompt = manager.assemble_system_prompt(context)

    assert "For cross-session or dependency-based project work" in prompt
    assert "create_task, list_tasks, get_task, claim_task, and complete_task" in prompt
    assert "Use todo_write for the current task's execution checklist." in prompt
```

- [ ] **Step 2: Update failing CLI tests**

In `my-agent/tests/test_cli_s07.py`, update `test_build_loop_registers_load_skill_and_injects_catalog()` expected `tool_names`:

```python
    assert tool_names == [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "todo_write",
        "task",
        "load_skill",
        "compact",
        "create_task",
        "list_tasks",
        "get_task",
        "claim_task",
        "complete_task",
    ]
```

Add this assertion to the same test after the todo assertion:

```python
    assert "For cross-session or dependency-based project work" in system_prompt
```

Update `test_build_loop_configures_system_prompt_manager_with_all_tools()` expected tuple:

```python
    assert context.enabled_tools == (
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "todo_write",
        "task",
        "load_skill",
        "compact",
        "create_task",
        "list_tasks",
        "get_task",
        "claim_task",
        "complete_task",
    )
```

Append this test near the other `build_loop` tests:

```python
def test_build_loop_keeps_task_graph_tools_out_of_subagent_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    task_tool = loop.registry._tools["task"]
    child_tool_names = [tool.name for tool in task_tool.tools]
    assert child_tool_names == [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
    ]
    assert "create_task" not in child_tool_names
    assert "complete_task" not in child_tool_names
```

Rename `test_main_prints_s11_title()` to `test_main_prints_s12_title()` and update expectations:

```python
def test_main_prints_s12_title(monkeypatch, capsys):
    class RecordingLoop:
        def run(self, user_text, messages=None):
            return ModelResponse(final_text=f"reply:{user_text}")

    inputs = iter(["q"])
    prompts = []
    monkeypatch.setattr(cli, "build_loop", lambda: RecordingLoop())
    monkeypatch.setattr(
        "builtins.input", lambda prompt: prompts.append(prompt) or next(inputs)
    )

    cli.main()

    output = capsys.readouterr().out
    assert "my-agent s12: Task System" in output
    assert prompts == ["s12 >> "]
```

- [ ] **Step 3: Run prompt and CLI tests to verify they fail**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system\my-agent
```

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py tests\test_cli_s07.py -q
```

Expected: FAIL because task-system prompt guidance and S12 CLI wiring are not implemented yet.

- [ ] **Step 4: Add task-system prompt guidance**

In `my-agent/my_agent/core/system_prompt.py`, add this block after the existing `todo_write` section and before skills:

```python
        task_tools = {
            "create_task",
            "list_tasks",
            "get_task",
            "claim_task",
            "complete_task",
        }
        if task_tools.issubset(set(context.enabled_tools)):
            sections.append(
                "For cross-session or dependency-based project work, use the "
                "task system: create_task, list_tasks, get_task, claim_task, "
                "and complete_task. Use todo_write for the current task's "
                "execution checklist."
            )
```

- [ ] **Step 5: Wire S12 tools into CLI**

In `my-agent/my_agent/cli.py`, add imports:

```python
from my_agent.core.tasks import TaskManager
from my_agent.tools.tasks import (
    ClaimTaskTool,
    CompleteTaskTool,
    CreateTaskTool,
    GetTaskTool,
    ListTasksTool,
)
```

After `memory_manager = MemoryManager(...)`, create:

```python
    task_manager = TaskManager(root=root)
```

Extend the main `tools` list after `CompactTool()`:

```python
        CompactTool(),
        CreateTaskTool(task_manager),
        ListTasksTool(task_manager),
        GetTaskTool(task_manager),
        ClaimTaskTool(task_manager),
        CompleteTaskTool(task_manager),
```

Do not add these tools to `subagent_tools`.

Update the CLI title and prompt:

```python
    print("my-agent s12: Task System")
```

```python
            user_text = input("s12 >> ").strip()
```

Update the `main()` docstring prompt reference from `s11 >>` to `s12 >>`.

- [ ] **Step 6: Run prompt and CLI tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py tests\test_cli_s07.py -q
```

Expected: PASS.

- [ ] **Step 7: Run S12 focused tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_tasks.py tests\test_task_tools.py tests\test_system_prompt.py tests\test_cli_s07.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit CLI and prompt wiring**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git add my-agent\my_agent\core\system_prompt.py my-agent\my_agent\cli.py my-agent\tests\test_system_prompt.py my-agent\tests\test_cli_s07.py
git commit -m "feat: wire s12 task system into cli"
```

---

### Task 4: README Updates And Full Verification

**Files:**
- Modify: `README.md`
- Modify: `my-agent/README.md`

- [ ] **Step 1: Update root README**

In `README.md`, change:

```markdown
The runnable project lives in [`my-agent/`](my-agent/). Its implementation currently covers S01-S11.
```

to:

```markdown
The runnable project lives in [`my-agent/`](my-agent/). Its implementation currently covers S01-S12.
```

Add this bullet after S11:

```markdown
- S12: persistent task graph stored in `.tasks/`, with dependency-aware `create_task`, `list_tasks`, `get_task`, `claim_task`, and `complete_task` tools.
```

Update the CLI startup block:

```text
my-agent s12: Task System
s12 >>
```

- [ ] **Step 2: Update subproject README**

In `my-agent/README.md`, add this section after S11:

```markdown
当前 s12 已实现：

- `.tasks/task_*.json` 持久化任务图
- `TaskManager` 创建、读取、列出、认领和完成任务
- `blockedBy` 依赖未完成或缺失时阻止 `claim_task`
- 完成任务后报告刚刚解锁的下游任务
- 主代理开放 `create_task`、`list_tasks`、`get_task`、`claim_task`、`complete_task`
- 一次性子代理仍只开放基础文件和 bash 工具，不直接修改跨会话任务图
```

Add these examples to the prompt list:

```text
Create three persistent tasks for schema, API, and tests. Make API blocked by schema and tests blocked by API.
List tasks, claim the first unblocked task, then complete it.
Get the full JSON for the API task.
```

- [ ] **Step 3: Verify README text**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
rg -n "S01-S12|S12:|s12|create_task|complete_task" README.md my-agent\README.md
```

Expected: output includes root S12 progress, S12 CLI startup text, the subproject S12 section, and task-tool examples.

- [ ] **Step 4: Run focused S12 tests**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system\my-agent
```

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_tasks.py tests\test_task_tools.py tests\test_system_prompt.py tests\test_cli_s07.py -q
```

Expected: PASS.

- [ ] **Step 5: Run full test suite**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
```

Expected: PASS for the full suite.

- [ ] **Step 6: Run whitespace check**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 7: Review behavior against the spec**

Confirm:

- `.tasks/` is created lazily before writes.
- `TaskRecord` persists `blockedBy` exactly with tutorial spelling.
- `TaskManager` owns all task JSON reads and writes.
- `list_tasks()` is deterministic and ignores unrelated files.
- `claim_task()` rejects missing or incomplete dependencies.
- `complete_task()` only accepts in-progress tasks.
- completing a task reports newly unblocked downstream tasks.
- all five task tools return `ToolResult`, including expected errors.
- main agent tool list includes S12 tools.
- one-shot S06 subagent tool list still excludes S12 task graph tools.
- system prompt distinguishes persistent task graph from `todo_write`.
- README files mention S12 and the new tools.
- existing S08-S11 tests still pass.

- [ ] **Step 8: Commit README updates**

Working directory:

```text
D:\ai-project\code-agent\.worktrees\s12-task-system
```

Run:

```powershell
git add README.md my-agent\README.md
git commit -m "docs: document s12 task system"
```

- [ ] **Step 9: Inspect final branch status**

Run:

```powershell
git status --short --branch
git log --oneline -8
```

Expected: clean `codex/s12-task-system` branch with S12 commits at the top.

---

## Self Review

- Spec coverage: Task 1 covers persistent records, validation, dependencies, claim, completion, and unblocked reporting. Task 2 covers the five tool wrappers and expected user-facing outputs. Task 3 covers runtime prompt and CLI registration while preserving subagent isolation. Task 4 covers docs, full verification, and spec checklist.
- Scope check: This plan implements S12 only. It does not add background execution, cron, teams, autonomous claiming, worktree binding, MCP, cycle detection, file locks, or release/unclaim.
- Type consistency: The plan uses `TaskRecord`, `TaskManager`, `TaskError`, `TaskNotFoundError`, `TaskBlockedError`, `InvalidTaskTransitionError`, `blockedBy`, and the five tool class names consistently across tests, implementation, CLI, and docs.
