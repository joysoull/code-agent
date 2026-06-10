# S10 System Prompt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the S09 hardcoded provider prompt with runtime system-prompt assembly, real-state context, and deterministic prompt-string caching.

**Architecture:** Add `SystemPromptManager` in `my_agent.core.system_prompt` to own prompt sections, context derivation, and cache behavior. `AgentLoop` will ask this manager for request-scoped `system_context` before every provider request, while S09 memory full-content injection remains a request-message concern.

**Tech Stack:** Python 3.9, pytest, dataclasses, pathlib, json.

---

## File Structure

- Create: `my-agent/my_agent/core/system_prompt.py`
  - Defines `PromptContext`, `PromptCacheStats`, and `SystemPromptManager`.
- Create: `my-agent/tests/test_system_prompt.py`
  - Unit tests prompt assembly, real-state context, and cache behavior.
- Modify: `my-agent/my_agent/core/loop.py`
  - Adds optional `system_prompt` dependency and refreshes prompt context before each provider request.
- Modify: `my-agent/tests/test_agent_loop.py`
  - Tests loop integration and post-tool-round prompt refresh.
- Modify: `my-agent/my_agent/cli.py`
  - Wires `SystemPromptManager`, reduces main provider base system prompt, updates S10 title and prompt.
- Modify: `my-agent/tests/test_cli_s07.py`
  - Updates CLI construction assertions for S10 prompt assembly while preserving S07-S09 tool/memory checks.

Existing untracked files in `my-agent/s05_demo.py`, `my-agent/s05_demo_test.py`, `my-agent/test.py`, and `my-agent/test.txt` are unrelated and must not be staged or modified.

---

### Task 1: System Prompt Manager

**Files:**
- Create: `my-agent/tests/test_system_prompt.py`
- Create: `my-agent/my_agent/core/system_prompt.py`

- [ ] **Step 1: Write failing system prompt tests**

Create `my-agent/tests/test_system_prompt.py`:

```python
from pathlib import Path

from my_agent.core.system_prompt import PromptContext, SystemPromptManager


class MemoryStub:
    def __init__(self, index: str = ""):
        self.index = index

    def read_memory_index(self) -> str:
        return self.index


def test_update_context_uses_real_state_not_message_keywords(tmp_path):
    memory = MemoryStub("")
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash", "read_file"],
        skills_catalog="",
        memory=memory,
    )

    context = manager.update_context([
        {"role": "user", "content": "please remember this"}
    ])

    assert context.workspace == str(tmp_path)
    assert context.enabled_tools == ("bash", "read_file")
    assert context.skills_catalog == ""
    assert context.memory_index == ""


def test_assemble_system_prompt_includes_core_sections(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash", "read_file", "todo_write"],
        skills_catalog="",
        memory=None,
    )
    context = PromptContext(
        workspace=str(tmp_path),
        enabled_tools=("bash", "read_file", "todo_write"),
    )

    prompt = manager.assemble_system_prompt(context)

    assert f"You are a coding agent at {tmp_path}." in prompt
    assert f"Working directory: {tmp_path}" in prompt
    assert "Available tools: bash, read_file, todo_write" in prompt
    assert "Before starting any multi-step task, use todo_write" in prompt
    assert "Destructive operations require approval." in prompt


def test_assemble_system_prompt_loads_conditional_sections(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["task", "load_skill"],
        skills_catalog="- **code-review**: Review code.",
        memory=MemoryStub("- [Python](python.md) - Python style"),
    )
    context = manager.update_context([])

    prompt = manager.assemble_system_prompt(context)

    assert "Skills available:\n- **code-review**: Review code." in prompt
    assert "Use load_skill to get full details" in prompt
    assert "For complex sub-problems, use task to spawn a subagent." in prompt
    assert "Relevant memories:\n- [Python](python.md) - Python style" in prompt
    assert "Relevant memories are injected below when available." in prompt


def test_get_system_prompt_caches_equivalent_contexts(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="",
        memory=None,
    )
    context = PromptContext(workspace=str(tmp_path), enabled_tools=("bash",))

    first = manager.get_system_prompt(context)
    second = manager.get_system_prompt(context)

    assert second == first
    assert manager.stats.assemblies == 1
    assert manager.stats.cache_hits == 1


def test_get_system_prompt_reassembles_when_context_changes(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="",
        memory=None,
    )

    first = manager.get_system_prompt(
        PromptContext(workspace=str(tmp_path), enabled_tools=("bash",))
    )
    second = manager.get_system_prompt(
        PromptContext(workspace=str(tmp_path), enabled_tools=("bash", "glob"))
    )

    assert first != second
    assert manager.stats.assemblies == 2
    assert manager.stats.cache_hits == 0


def test_cache_key_handles_non_ascii_context_values(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="- **审查**: 中文说明",
        memory=MemoryStub("- [偏好](pref.md) - 使用中文"),
    )
    context = manager.update_context([])

    prompt = manager.get_system_prompt(context)
    cached = manager.get_system_prompt(context)

    assert "中文说明" in prompt
    assert "使用中文" in prompt
    assert cached == prompt
    assert manager.stats.cache_hits == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py -q
```

Working directory: `my-agent`

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.core.system_prompt'`.

- [ ] **Step 3: Add minimal prompt manager implementation**

Create `my-agent/my_agent/core/system_prompt.py`:

```python
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from my_agent.core.memory import MemoryManager


@dataclass(frozen=True)
class PromptContext:
    workspace: str
    enabled_tools: tuple[str, ...] = field(default_factory=tuple)
    skills_catalog: str = ""
    memory_index: str = ""


@dataclass
class PromptCacheStats:
    assemblies: int = 0
    cache_hits: int = 0


class SystemPromptManager:
    def __init__(
        self,
        root: Path,
        tool_names: Callable[[], list[str]],
        skills_catalog: Callable[[], str] | str = "",
        memory: Optional[MemoryManager] = None,
        extra_sections: Optional[dict[str, str]] = None,
    ):
        self.root = root
        self.tool_names = tool_names
        self.skills_catalog = skills_catalog
        self.memory = memory
        self.extra_sections = dict(extra_sections or {})
        self.stats = PromptCacheStats()
        self._last_context_key: Optional[str] = None
        self._last_prompt: Optional[str] = None

    def update_context(self, messages=None) -> PromptContext:
        catalog = (
            self.skills_catalog()
            if callable(self.skills_catalog)
            else str(self.skills_catalog or "")
        )
        memory_index = self.memory.read_memory_index() if self.memory is not None else ""
        return PromptContext(
            workspace=str(self.root),
            enabled_tools=tuple(self.tool_names()),
            skills_catalog=catalog.strip(),
            memory_index=memory_index.strip(),
        )

    def assemble_system_prompt(self, context: PromptContext) -> str:
        sections = [
            f"You are a coding agent at {context.workspace}. Act, don't explain.",
            f"Working directory: {context.workspace}",
            "Available tools: " + (
                ", ".join(context.enabled_tools) if context.enabled_tools else "(none)"
            ),
        ]
        if "todo_write" in context.enabled_tools:
            sections.append(
                "Before starting any multi-step task, use todo_write to plan your steps. "
                "Update status as you go."
            )
        if context.skills_catalog:
            skills_text = f"Skills available:\n{context.skills_catalog}"
            if "load_skill" in context.enabled_tools:
                skills_text += "\nUse load_skill to get full details when a task calls for a listed skill."
            sections.append(skills_text)
        if "task" in context.enabled_tools:
            sections.append("For complex sub-problems, use task to spawn a subagent.")
        sections.append("Use tools to solve tasks. Destructive operations require approval.")
        if context.memory_index:
            sections.append(
                "Relevant memories:\n"
                f"{context.memory_index}\n\n"
                "Relevant memories are injected below when available."
            )
        for key in sorted(self.extra_sections):
            value = self.extra_sections[key].strip()
            if value:
                sections.append(value)
        return "\n\n".join(sections)

    def get_system_prompt(self, context: PromptContext) -> str:
        key = json.dumps(asdict(context), sort_keys=True, ensure_ascii=False, default=str)
        if key == self._last_context_key and self._last_prompt is not None:
            self.stats.cache_hits += 1
            return self._last_prompt
        prompt = self.assemble_system_prompt(context)
        self._last_context_key = key
        self._last_prompt = prompt
        self.stats.assemblies += 1
        return prompt

    def invalidate_cache(self) -> None:
        self._last_context_key = None
        self._last_prompt = None
```

- [ ] **Step 4: Run system prompt tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py -q
```

Working directory: `my-agent`

Expected: PASS.

- [ ] **Step 5: Commit prompt manager work**

Run:

```powershell
git add my-agent\my_agent\core\system_prompt.py my-agent\tests\test_system_prompt.py
git commit -m "feat: add system prompt manager"
```

---

### Task 2: AgentLoop Prompt Manager Integration

**Files:**
- Modify: `my-agent/my_agent/core/loop.py`
- Modify: `my-agent/tests/test_agent_loop.py`

- [ ] **Step 1: Add failing loop integration tests**

Append to `my-agent/tests/test_agent_loop.py`:

```python
class RecordingSystemPrompt:
    def __init__(self):
        self.update_lengths = []
        self.contexts_seen = []

    def update_context(self, messages=None):
        length = len(messages or [])
        self.update_lengths.append(length)
        return {"message_count": length}

    def get_system_prompt(self, context):
        self.contexts_seen.append(context)
        return f"prompt:{context['message_count']}"


def test_agent_loop_passes_system_prompt_manager_context_to_provider():
    provider = FakeProvider([ModelResponse(final_text="done")])
    prompt = RecordingSystemPrompt()
    loop = AgentLoop(provider=provider, tools=[], system_prompt=prompt)

    loop.run("hello")

    assert prompt.update_lengths == [1]
    assert provider.system_contexts_seen == ["prompt:1"]


def test_agent_loop_refreshes_system_prompt_after_tool_round():
    provider = FakeProvider.tool_then_text(
        tool_name="echo",
        tool_input={"text": "hello"},
        final_text="done",
    )
    prompt = RecordingSystemPrompt()
    loop = AgentLoop(provider=provider, tools=[EchoTool()], system_prompt=prompt)

    loop.run("say hello")

    assert prompt.update_lengths == [1, 3]
    assert provider.system_contexts_seen == ["prompt:1", "prompt:3"]
```

- [ ] **Step 2: Run loop tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_passes_system_prompt_manager_context_to_provider tests\test_agent_loop.py::test_agent_loop_refreshes_system_prompt_after_tool_round -q
```

Working directory: `my-agent`

Expected: FAIL with `TypeError: AgentLoop.__init__() got an unexpected keyword argument 'system_prompt'`.

- [ ] **Step 3: Wire prompt manager into AgentLoop**

Modify imports in `my-agent/my_agent/core/loop.py`:

```python
from my_agent.core.system_prompt import SystemPromptManager
```

Extend `AgentLoop.__init__`:

```python
    def __init__(
        self,
        provider: ChatProvider,
        tools: list[Tool],
        hooks: Optional[HookRegistry] = None,
        compaction: Optional[CompactionManager] = None,
        memory: Optional[MemoryManager] = None,
        system_prompt: Optional[SystemPromptManager] = None,
    ):
        self.provider = provider
        self.registry = ToolRegistry(tools)
        self.hooks = hooks or HookRegistry()
        self.compaction = compaction
        self.memory = memory
        self.system_prompt = system_prompt
        self.rounds_since_todo = 0
```

Update the start of `run()`:

```python
        loaded_memories = ""
        fallback_system_context = ""
        if self.memory is not None:
            loaded_memories = self.memory.load_memories(messages)
            fallback_system_context = self.memory.system_memory_section()
```

Update the provider request block:

```python
            request_messages = _inject_memories_for_request(
                messages,
                memory_turn,
                user_text,
                loaded_memories,
            )
            system_context = fallback_system_context
            if self.system_prompt is not None:
                prompt_context = self.system_prompt.update_context(messages)
                system_context = self.system_prompt.get_system_prompt(prompt_context)
            try:
                response = self.provider.create_message(
                    request_messages,
                    tool_defs,
                    system_context=system_context,
                )
```

Keep all compaction, reactive retry, tool execution, memory extraction, and todo behavior unchanged.

- [ ] **Step 4: Run loop tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py -q
```

Working directory: `my-agent`

Expected: PASS.

- [ ] **Step 5: Run prompt manager tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py -q
```

Working directory: `my-agent`

Expected: PASS.

- [ ] **Step 6: Commit loop integration**

Run:

```powershell
git add my-agent\my_agent\core\loop.py my-agent\tests\test_agent_loop.py
git commit -m "feat: use assembled system prompts in loop"
```

---

### Task 3: CLI S10 Wiring

**Files:**
- Modify: `my-agent/my_agent/cli.py`
- Modify: `my-agent/tests/test_cli_s07.py`

- [ ] **Step 1: Add failing CLI assertions**

Update `test_build_loop_registers_load_skill_and_injects_catalog` in `my-agent/tests/test_cli_s07.py` so the prompt assertions inspect `loop.system_prompt` instead of `loop.provider.kwargs["system"]`:

```python
    assert loop.provider.kwargs["system"] == "You are a coding agent."
    assert loop.system_prompt is not None
    prompt_context = loop.system_prompt.update_context([])
    system_prompt = loop.system_prompt.get_system_prompt(prompt_context)
    assert "Skills available:" in system_prompt
    assert "- **code-review**: Review code for bugs." in system_prompt
    assert (
        "Before starting any multi-step task, use todo_write to plan your steps."
        in system_prompt
    )
    assert (
        "For multi-step tasks, your first tool call must be todo_write."
        not in system_prompt
    )
```

Append this test to `my-agent/tests/test_cli_s07.py`:

```python
def test_build_loop_configures_system_prompt_manager_with_all_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    context = loop.system_prompt.update_context([])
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
    )
```

Update `test_main_prints_s09_title_and_prompt` into:

```python
def test_main_prints_s10_title(monkeypatch, capsys):
    class RecordingLoop:
        def run(self, user_text, messages=None):
            return ModelResponse(final_text=f"reply:{user_text}")

    inputs = iter(["q"])
    prompts = []
    monkeypatch.setattr(cli, "build_loop", lambda: RecordingLoop())
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or next(inputs))

    cli.main()

    output = capsys.readouterr().out
    assert "my-agent s10: System Prompt" in output
    assert prompts == ["s10 >> "]
```

- [ ] **Step 2: Run CLI tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_cli_s07.py -q
```

Working directory: `my-agent`

Expected: FAIL because `loop.system_prompt` is not configured and the CLI title is still S09.

- [ ] **Step 3: Wire SystemPromptManager in CLI**

Add import in `my-agent/my_agent/cli.py`:

```python
from my_agent.core.system_prompt import SystemPromptManager
```

Change the main provider construction:

```python
    provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system="You are a coding agent.",
    )
```

Build `memory_manager`, `tools`, and `system_prompt` before returning the loop:

```python
    memory_manager = MemoryManager(
        root=root,
        selection_provider=memory_provider,
        extraction_provider=memory_provider,
    )
    tools = [
        *base_tools,
        TodoWriteTool(),
        TaskTool(
            provider_factory=build_subagent_provider,
            tools=subagent_tools,
            hooks=hooks,
        ),
        LoadSkillTool(skill_registry),
        CompactTool(),
    ]

    def tool_names() -> list[str]:
        return [tool.name for tool in tools]

    system_prompt = SystemPromptManager(
        root=root,
        tool_names=tool_names,
        skills_catalog=skill_registry.catalog,
        memory=memory_manager,
    )

    return AgentLoop(
        provider=provider,
        tools=tools,
        hooks=hooks,
        compaction=compaction,
        memory=memory_manager,
        system_prompt=system_prompt,
    )
```

Update CLI display:

```python
    print("my-agent s10: System Prompt")
```

```python
            user_text = input("s10 >> ").strip()
```

- [ ] **Step 4: Run CLI tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_cli_s07.py -q
```

Working directory: `my-agent`

Expected: PASS.

- [ ] **Step 5: Run focused S10 tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_system_prompt.py tests\test_agent_loop.py tests\test_cli_s07.py -q
```

Working directory: `my-agent`

Expected: PASS.

- [ ] **Step 6: Commit CLI wiring**

Run:

```powershell
git add my-agent\my_agent\cli.py my-agent\tests\test_cli_s07.py
git commit -m "feat: wire s10 system prompt into cli"
```

---

### Task 4: Full Verification And Review

**Files:**
- Verify all changed files.

- [ ] **Step 1: Run full test suite**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
```

Working directory: `my-agent`

Expected: PASS for the full `my-agent` test suite.

- [ ] **Step 2: Run whitespace check**

Run:

```powershell
git diff --check
```

Working directory: repository root.

Expected: no output and exit code 0.

- [ ] **Step 3: Inspect status**

Run:

```powershell
git status --short
git log --oneline -5
```

Expected: only the four pre-existing untracked files remain unstaged, and S10 commits are at the top of `master`.

- [ ] **Step 4: Review behavior against the spec**

Confirm these exact points before declaring the work complete:

- `SystemPromptManager` has topic sections rather than one hardcoded CLI prompt.
- `update_context()` derives workspace, tool list, skill catalog, and memory index from real runtime state.
- `get_system_prompt()` uses deterministic JSON serialization for caching.
- Prompt context refreshes before every provider request, including after tool rounds.
- S09 memory full-content request injection remains unchanged.
- The CLI provider base system is minimal.
- The CLI title and prompt show S10.
- Existing S01-S09 tests still pass.

- [ ] **Step 5: Commit final review fixes if needed**

If review changes are made, run:

```powershell
git add my-agent\my_agent my-agent\tests docs\superpowers
git commit -m "fix: polish s10 system prompt behavior"
```

Expected: this commit exists only if Step 4 required edits.

---

## Self Review

- Spec coverage: Task 1 covers prompt sections, real-state context, and deterministic cache. Task 2 covers AgentLoop per-request prompt refresh and S09 fallback behavior. Task 3 covers CLI wiring, minimal provider system prompt, full tool list, and S10 title. Task 4 covers full verification and spec checklist.
- Scope check: The plan implements S10 only. It does not add S11 error recovery, API-level cache boundaries, MCP sections, output styles, coordinator mode, proactive modes, or user-context reminders.
- Type consistency: `PromptContext`, `PromptCacheStats`, `SystemPromptManager`, `AgentLoop(..., system_prompt=...)`, and CLI `tool_names()` are introduced before later tasks use them.
