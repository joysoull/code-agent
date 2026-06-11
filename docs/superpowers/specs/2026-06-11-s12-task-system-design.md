# S12 Task System Design

## Context

S12 follows the updated tutorial in `learn-claude-code/s12_task_system`.
The current `my-agent` project already implements S01-S11 as a real modular
agent harness:

- S05 `todo_write` keeps an in-process execution checklist for the current
  user task.
- S06 `task` launches a one-shot subagent with fresh context.
- S08 compaction, S09 memory, S10 runtime system prompt assembly, and S11
  recovery all run through the existing `AgentLoop`.

S12 should add a persistent task graph without replacing those systems. The
task graph is a cross-session planning layer, while `todo_write` remains the
current-turn execution checklist.

## Goals

- Add a file-backed task system stored under `.tasks/`.
- Support task creation, listing, detail lookup, claiming, and completion.
- Preserve tutorial semantics for `blockedBy` dependencies.
- Expose five new tools to the main agent:
  `create_task`, `list_tasks`, `get_task`, `claim_task`, and `complete_task`.
- Keep the implementation reusable for later S15-S18 team and worktree
  chapters.
- Preserve all existing S01-S11 behavior.

## Non-Goals

- Do not implement dependency cycle detection.
- Do not implement file locks or concurrent claim protection.
- Do not implement release/unclaim or task reassignment.
- Do not bind tasks to worktrees; that belongs to S18.
- Do not expose task graph tools to one-shot S06 subagents yet.
- Do not implement background execution, cron, teams, autonomy, or MCP.

## Design

### Task Data Model

Create `my_agent.core.tasks` with:

- `TaskRecord`
- `TaskManager`
- `VALID_TASK_STATUSES`

`TaskRecord` is the persisted JSON shape:

```python
@dataclass(frozen=True)
class TaskRecord:
    id: str
    subject: str
    description: str = ""
    status: str = "pending"
    owner: Optional[str] = None
    blockedBy: list[str] = field(default_factory=list)
```

Statuses are limited to:

- `pending`
- `in_progress`
- `completed`

The field name remains `blockedBy` to match the tutorial and to keep later
S15-S18 task-board examples aligned.

### Storage

`TaskManager` owns all disk access. It receives a workspace `root` and writes
tasks to:

```text
<root>/.tasks/task_<timestamp>_<random>.json
```

The manager creates `.tasks/` lazily before writes. Reads load only
`task_*.json` files and sort by filename for deterministic `list_tasks()`
output.

Task IDs follow the tutorial style:

```text
task_<unix_seconds>_<four_hex_chars>
```

The ID generator is injectable in tests so test cases can use stable IDs
without sleeps or randomness.

### Core Operations

`TaskManager.create_task(subject, description="", blockedBy=None)`:

- Requires a non-empty string subject.
- Requires `blockedBy` to be a list of strings when provided.
- Saves a new `pending` task with `owner=None`.
- Returns the created `TaskRecord`.

`TaskManager.list_tasks()`:

- Returns all persisted tasks sorted by filename.
- Ignores non-task files in `.tasks/`.

`TaskManager.get_task(task_id)`:

- Loads one task by ID.
- Raises `TaskNotFoundError` when no file exists.

`TaskManager.can_start(task_id)`:

- Returns false if any dependency in `blockedBy` is missing.
- Returns false if any dependency exists but is not `completed`.
- Returns true only when every dependency exists and is completed.

`TaskManager.claim_task(task_id, owner="agent")`:

- Allows only `pending -> in_progress`.
- Rejects already claimed/completed tasks through status checks.
- Rejects blocked tasks and reports the blocking dependency IDs.
- Sets `owner` and persists the update.

`TaskManager.complete_task(task_id)`:

- Allows only `in_progress -> completed`.
- Persists the completed status.
- Scans pending downstream tasks and reports which task subjects are now
  unblocked.

### Tool Layer

Create `my_agent.tools.tasks` with five small tool classes:

- `CreateTaskTool`
- `ListTasksTool`
- `GetTaskTool`
- `ClaimTaskTool`
- `CompleteTaskTool`

Each tool depends on one shared `TaskManager`. Tools return `ToolResult`
instead of throwing user-facing errors into `AgentLoop`.

Tool behavior:

- `create_task` returns `Created <id>: <subject>` and includes dependencies
  when present.
- `list_tasks` returns `No tasks. Use create_task to add some.` when empty.
- `list_tasks` otherwise returns one line per task with status, owner, and
  dependencies.
- `get_task` returns formatted JSON for a single task.
- `claim_task` returns `Claimed <id> (<subject>)` or a clear blocked/status
  error.
- `complete_task` returns `Completed <id> (<subject>)` and optional
  `Unblocked: ...`.

### CLI Wiring

`cli.build_loop()` creates a `TaskManager(root=root)` and adds the five task
tools to the main tool list after `compact`:

```text
bash, read_file, write_file, edit_file, glob,
todo_write, task, load_skill, compact,
create_task, list_tasks, get_task, claim_task, complete_task
```

The one-shot subagent tool list stays unchanged:

```text
bash, read_file, write_file, edit_file, glob
```

This keeps S06 subagents isolated and prevents a delegated one-shot subtask
from mutating the cross-session task board. Persistent teammate access will be
introduced later in the team chapters.

The CLI title and prompt update to:

```text
my-agent s12: Task System
s12 >>
```

### System Prompt Integration

`SystemPromptManager` already derives enabled tools from the real tool list.
S12 adds one prompt section when task graph tools are present:

```text
For cross-session or dependency-based project work, use the task system:
create_task, list_tasks, get_task, claim_task, and complete_task. Use
todo_write for the current task's execution checklist.
```

This keeps `todo_write` and task graph responsibilities distinct.

### Data Flow

```text
LLM tool_use
  -> ToolRegistry
  -> Task tool wrapper
  -> TaskManager
  -> .tasks/task_*.json
  -> ToolResult
  -> AgentLoop appends tool_result
  -> next model turn sees task outcome
```

### Error Handling

Task tools convert expected domain errors into `ToolResult(is_error=True)`:

- empty subject
- invalid `blockedBy`
- unknown task ID
- blocked task dependencies
- invalid status transition
- corrupt task JSON

Unexpected filesystem errors may still surface as tool errors with their
exception text. The loop should not special-case task errors.

### Testing Strategy

Unit tests for `TaskManager`:

- create and reload a persisted task.
- list tasks deterministically and ignore unrelated files.
- reject empty subjects and invalid dependency lists.
- treat missing dependencies as blocked.
- block claim until dependencies are completed.
- claim pending tasks and persist owner/status.
- reject completing tasks that are not in progress.
- report downstream tasks unblocked by completion.

Tool tests:

- each of the five tools maps valid input to the expected text.
- each tool returns `is_error=True` for expected invalid input.

CLI/prompt tests:

- `build_loop()` registers all five S12 tools for the main agent.
- `task` subagent still receives only the five base tools.
- `SystemPromptManager` includes task-system guidance when task tools exist.
- CLI title and prompt show S12.

Regression tests:

- Existing S08-S11 loop, memory, prompt, recovery, and CLI tests continue to
  pass.

## Acceptance Criteria

- `.tasks/` file-backed task graph works through the five tutorial tools.
- `blockedBy` dependencies prevent premature claiming.
- Completing a task reports newly unblocked downstream tasks.
- Main agent sees task tools; one-shot subagents do not.
- S05 `todo_write` remains the current-turn checklist and is not replaced.
- S08-S11 behavior remains unchanged.
- README files mention S12 and the new task-system tools.
