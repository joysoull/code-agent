# S05 Todo Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the implemented S05 todo behavior with the root `learn-claude-code/s05_todo_write/code.py` tutorial.

**Architecture:** Keep the existing modular harness, but remove the extra hard gate that blocks non-`todo_write` tools on multi-step prompts. Planning remains model-guided through the system prompt and the existing 3-tool-round reminder.

**Tech Stack:** Python 3.9, pytest, existing `my_agent` modules.

---

### Task 1: Replace The Todo Hard Gate With Tutorial-Guided Behavior

**Files:**
- Modify: `my-agent/tests/test_agent_loop.py`
- Modify: `my-agent/tests/test_cli_s07.py`
- Modify: `my-agent/my_agent/core/loop.py`
- Modify: `my-agent/my_agent/cli.py`
- Modify: `my-agent/README.md`

- [ ] **Step 1: Write the failing behavior test**

In `my-agent/tests/test_agent_loop.py`, replace the old `todo_write required` test with:

```python
def test_agent_loop_allows_non_todo_tool_first_for_multistep_tasks():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_fake_1",
                name="bash",
                input={"command": "python s05_demo_test.py"},
            )
        ]),
        ModelResponse(final_text="done"),
    ])
    tool = RecordingTool()
    loop = AgentLoop(provider=provider, tools=[tool, TodoWriteTool()])

    result = loop.run("Create a file, then run tests")

    assert result.final_text == "done"
    assert tool.calls == [{"command": "python s05_demo_test.py"}]
    assert all(
        not (
            isinstance(message["content"], list)
            and message["content"]
            and "todo_write required" in str(message["content"][0].get("content", ""))
        )
        for message in provider.messages_seen
    )
```

- [ ] **Step 2: Write the failing CLI prompt test**

In `my-agent/tests/test_cli_s07.py`, assert the system prompt contains the tutorial guidance and not the hard rule:

```python
assert "Before starting any multi-step task, use todo_write to plan your steps." in loop.provider.kwargs["system"]
assert "For multi-step tasks, your first tool call must be todo_write." not in loop.provider.kwargs["system"]
```

- [ ] **Step 3: Write the failing persistent reminder counter test**

In `my-agent/tests/test_agent_loop.py`, add:

```python
def test_agent_loop_todo_reminder_counter_persists_between_user_prompts():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "one"})
        ]),
        ModelResponse(final_text="first done"),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_2", name="echo", input={"text": "two"})
        ]),
        ModelResponse(final_text="second done"),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_3", name="echo", input={"text": "three"})
        ]),
        ModelResponse(final_text="third done"),
        ModelResponse(final_text="fourth done"),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool()])
    history = []

    loop.run("first", messages=history)
    loop.run("second", messages=history)
    result = loop.run("third", messages=history)

    assert result.final_text == "third done"
    assert provider.messages_seen[-1] == {
        "role": "user",
        "content": "<reminder>Update your todos.</reminder>",
    }
```

- [ ] **Step 4: Run RED tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_allows_non_todo_tool_first_for_multistep_tasks tests\test_agent_loop.py::test_agent_loop_todo_reminder_counter_persists_between_user_prompts tests\test_cli_s07.py::test_build_loop_registers_load_skill_and_injects_catalog -q
```

Expected: tests fail because the loop still blocks non-`todo_write` first, the reminder counter is still scoped to one `run()`, and the CLI still contains the hard-rule prompt.

- [ ] **Step 5: Remove hard-gate implementation**

In `my-agent/my_agent/core/loop.py`, delete `TODO_REQUIRED_MESSAGE`, `MULTI_STEP_MARKERS`, `looks_like_multistep_task`, `todo_required`, `todo_used`, and the branch that appends `TODO_REQUIRED_MESSAGE` tool results. Move `rounds_since_todo` to `self.rounds_since_todo` so it persists across calls to `run()` on the same `AgentLoop`, and reset it when a `todo_write` tool call occurs.

- [ ] **Step 6: Update CLI system prompt and README**

In `my-agent/my_agent/cli.py`, replace:

```python
"For multi-step tasks, your first tool call must be todo_write. "
```

with:

```python
"Before starting any multi-step task, use todo_write to plan your steps. "
```

In `my-agent/README.md`, replace the S05 hard-rule bullet with tutorial-aligned prompt guidance.

- [ ] **Step 7: Run GREEN focused tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py tests\test_cli_s07.py -q
```

Expected: focused tests pass.

- [ ] **Step 8: Run full verification**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
git diff --check
```

Expected: all tests pass and `git diff --check` has no whitespace errors.

- [ ] **Step 9: Commit**

Run:

```powershell
git add docs\superpowers\plans\2026-06-11-s05-todo-alignment.md my-agent\tests\test_agent_loop.py my-agent\tests\test_cli_s07.py my-agent\my_agent\core\loop.py my-agent\my_agent\cli.py my-agent\README.md
git commit -m "fix: align s05 todo behavior with tutorial"
```
