# S03 Permission Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a permission pipeline before tool execution so dangerous tool calls are denied or require user approval before they can run.

**Architecture:** Keep `AgentLoop` responsible for orchestration only. Add a focused permission module that returns allow, deny, or ask decisions; the loop converts denied approval into a `tool_result` so the model can recover.

**Tech Stack:** Python 3.9+, pytest, standard library `dataclasses`, `enum`, `pathlib`, and existing `ToolRegistry`/`ToolResult` abstractions.

---

## File Structure

- Create: `my-agent/my_agent/permissions.py` — permission decisions, static policy, and approval adapters.
- Modify: `my-agent/my_agent/core/loop.py` — call the permission checker before `ToolRegistry.run()`.
- Modify: `my-agent/my_agent/cli.py` — construct the default permission policy and terminal approver.
- Modify: `my-agent/my_agent/tools/bash.py` — remove the temporary s01 hardcoded guard after loop-level permission is covered by tests.
- Create: `my-agent/tests/test_permissions.py` — unit tests for deny, ask, allow, and approver behavior.
- Modify: `my-agent/tests/test_agent_loop.py` — verify denied tools are not executed and approved tools are executed.
- Modify: `my-agent/tests/test_bash_tool.py` — keep bash focused on shell execution, not policy decisions.

## Design Notes

- Deny list runs first and is not overridable. It covers commands such as `rm -rf /`, `sudo`, `shutdown`, `reboot`, `mkfs`, `dd if=`, and writes to block devices.
- Ask rules cover context-dependent operations: bash commands containing `rm `, `del `, `Remove-Item`, redirection into `/etc/`, or `chmod 777`; file writes/edits outside the configured workspace root.
- File tools still keep `safe_path`. Permission is the pre-execution gate; path safety remains the tool-level last line of defense.
- CLI prompts only for `ask`. Tests inject deterministic approvers so no automated test blocks on stdin.
- Chinese comments should explain why permission is centralized and why denial is returned as tool output instead of raising.

## Task 1: Permission Policy Red-Green

**Files:**
- Create: `my-agent/tests/test_permissions.py`
- Create: `my-agent/my_agent/permissions.py`

- [ ] **Step 1: Write failing permission policy tests**

```python
from my_agent.permissions import DecisionBehavior, PermissionPolicy


def test_policy_denies_hard_blocked_bash_command(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("bash", {"command": "sudo reboot"})

    assert decision.behavior is DecisionBehavior.DENY
    assert "deny list" in decision.reason.lower()


def test_policy_asks_for_destructive_bash_command(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.ASK
    assert "destructive" in decision.reason.lower()


def test_policy_asks_for_write_outside_workspace(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("write_file", {"path": "../outside.txt", "content": "x"})

    assert decision.behavior is DecisionBehavior.ASK
    assert "outside workspace" in decision.reason.lower()


def test_policy_allows_regular_read_and_safe_write(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    assert policy.check("read_file", {"path": "README.md"}).behavior is DecisionBehavior.ALLOW
    assert policy.check("write_file", {"path": "notes.txt", "content": "x"}).behavior is DecisionBehavior.ALLOW
```

- [ ] **Step 2: Run test to verify RED**

Run: `.\.venv\Scripts\python -m pytest tests/test_permissions.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.permissions'`.

- [ ] **Step 3: Implement minimal permission module**

Create `PermissionDecision`, `DecisionBehavior`, and `PermissionPolicy.check(tool_name, args)`. Use `Path.resolve()` and `relative_to()` for workspace checks, not string prefix matching.

- [ ] **Step 4: Run permission tests**

Run: `.\.venv\Scripts\python -m pytest tests/test_permissions.py -v`

Expected: PASS.

## Task 2: Approval Adapters Red-Green

**Files:**
- Modify: `my-agent/tests/test_permissions.py`
- Modify: `my-agent/my_agent/permissions.py`

- [ ] **Step 1: Add failing approval tests**

```python
from my_agent.permissions import (
    AutoApprover,
    DecisionBehavior,
    PermissionDecision,
    PermissionManager,
    PermissionPolicy,
)


def test_permission_manager_denies_without_calling_approver(tmp_path):
    class ExplodingApprover:
        def approve(self, tool_name, args, reason):
            raise AssertionError("approver should not be called")

    manager = PermissionManager(PermissionPolicy(tmp_path), ExplodingApprover())

    decision = manager.check("bash", {"command": "sudo reboot"})

    assert decision.behavior is DecisionBehavior.DENY


def test_permission_manager_turns_rejected_ask_into_deny(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(allow=False))

    decision = manager.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.DENY
    assert "rejected" in decision.reason.lower()


def test_permission_manager_turns_accepted_ask_into_allow(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(allow=True))

    decision = manager.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.ALLOW
```

- [ ] **Step 2: Run tests to verify RED**

Run: `.\.venv\Scripts\python -m pytest tests/test_permissions.py -v`

Expected: FAIL because `PermissionManager` and `AutoApprover` do not exist.

- [ ] **Step 3: Implement approval adapters**

Add:

- `PermissionApprover` protocol with `approve(tool_name, args, reason) -> bool`
- `AutoApprover(allow: bool)` for tests and non-interactive defaults
- `TerminalApprover` for CLI `[y/N]` prompts
- `PermissionManager` that resolves `ASK` through the approver

- [ ] **Step 4: Run permission tests**

Run: `.\.venv\Scripts\python -m pytest tests/test_permissions.py -v`

Expected: PASS.

## Task 3: Agent Loop Integration Red-Green

**Files:**
- Modify: `my-agent/tests/test_agent_loop.py`
- Modify: `my-agent/my_agent/core/loop.py`

- [ ] **Step 1: Add failing loop permission tests**

```python
from my_agent.permissions import AutoApprover, PermissionManager, PermissionPolicy


class RecordingTool:
    name = "bash"
    description = "Record command."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self):
        self.calls = []

    def run(self, input_data: dict) -> ToolResult:
        self.calls.append(input_data)
        return ToolResult(content="executed")


def test_agent_loop_returns_permission_denied_without_executing_tool(tmp_path):
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "sudo reboot"},
        final_text="done",
    )
    tool = RecordingTool()
    permission = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    loop = AgentLoop(provider=provider, tools=[tool], permission=permission)

    loop.run("reboot")

    assert tool.calls == []
    result = provider.messages_seen[-1]["content"][0]
    assert result["is_error"] is True
    assert "permission denied" in result["content"].lower()


def test_agent_loop_executes_tool_when_permission_allows(tmp_path):
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "rm temp.txt"},
        final_text="done",
    )
    tool = RecordingTool()
    permission = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    loop = AgentLoop(provider=provider, tools=[tool], permission=permission)

    loop.run("remove temp")

    assert tool.calls == [{"command": "rm temp.txt"}]
```

- [ ] **Step 2: Run loop tests to verify RED**

Run: `.\.venv\Scripts\python -m pytest tests/test_agent_loop.py -v`

Expected: FAIL because `AgentLoop.__init__` has no `permission` argument.

- [ ] **Step 3: Integrate permission into `AgentLoop`**

Add optional `permission` dependency. Before `self.registry.run(...)`, call `permission.check(...)`. If denied, append a `tool_result` with `is_error=True` and continue to the next tool call.

- [ ] **Step 4: Run loop tests**

Run: `.\.venv\Scripts\python -m pytest tests/test_agent_loop.py -v`

Expected: PASS.

## Task 4: CLI and Bash Cleanup

**Files:**
- Modify: `my-agent/my_agent/cli.py`
- Modify: `my-agent/my_agent/tools/bash.py`
- Modify: `my-agent/tests/test_bash_tool.py`
- Modify: `my-agent/README.md`

- [ ] **Step 1: Update bash tests**

Remove the policy-specific bash guard test and keep `test_bash_tool_returns_command_output`. Bash should execute commands; permission decides whether a command is allowed.

- [ ] **Step 2: Run bash tests to verify current mismatch**

Run: `.\.venv\Scripts\python -m pytest tests/test_bash_tool.py -v`

Expected: PASS before cleanup, then still PASS after cleanup.

- [ ] **Step 3: Remove s01 guard from `BashTool`**

Delete the temporary hardcoded dangerous-command check. Keep timeout and output handling unchanged.

- [ ] **Step 4: Wire CLI permission**

In `build_loop()`, create:

```python
permission = PermissionManager(
    policy=PermissionPolicy(workspace_root=root),
    approver=TerminalApprover(),
)
```

Pass it to `AgentLoop`. Update prompt labels from `s01` to `s03`.

- [ ] **Step 5: Update README**

Document that normal reads and safe writes run directly, hard-denied commands are blocked, and destructive commands prompt for approval.

## Final Verification

Run:

```powershell
cd D:\ai-project\code-agent\my-agent
.\.venv\Scripts\python -m pytest -v
.\.venv\Scripts\python -c "from my_agent.cli import build_loop; loop = build_loop(); print('tool_count=' + str(len(loop.registry.definitions())))"
```

Expected:

- all tests pass
- CLI smoke prints `tool_count=5`

## Self-Review

- Spec coverage: deny, ask, allow, user approval, loop integration, CLI wiring, and bash guard cleanup are all represented.
- Placeholder scan: no TBD/TODO placeholders are present.
- Type consistency: `PermissionManager.check()` returns `PermissionDecision`; `AgentLoop` only depends on that public interface.
