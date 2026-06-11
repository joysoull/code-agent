from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import asdict, dataclass, field, replace
from json import JSONDecodeError
from pathlib import Path
from typing import Callable, Optional


VALID_TASK_STATUSES = {"pending", "in_progress", "completed"}
TASK_ID_PATTERN = re.compile(r"^task_[A-Za-z0-9_-]+$")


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
        self._validate_task_id(task_id)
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
        self._validate_task_id(task_id)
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
        self._validate_task_id(task.id)
        self._normalize_subject(task.subject)
        self._normalize_blocked_by(task.blockedBy)
        if task.status not in VALID_TASK_STATUSES:
            raise TaskError(
                f"Task {task.id} has invalid status '{task.status}'. "
                f"Use one of: {', '.join(sorted(VALID_TASK_STATUSES))}"
            )
        if task.owner is not None and not isinstance(task.owner, str):
            raise TaskError("Task owner must be a string or null")

    def _validate_task_id(self, task_id: str) -> None:
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.match(task_id):
            raise TaskError(f"Invalid task id: {task_id}")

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
        for item in blocked_by:
            self._validate_task_id(item)
        return list(blocked_by)
