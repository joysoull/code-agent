# S07 Skill Loading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two-level skill loading to `my-agent`: cheap skill catalog in the parent system prompt and full `SKILL.md` content via a `load_skill` tool.

**Architecture:** Add a focused `SkillRegistry` in `my_agent/core/skills.py` for scanning and lookup, plus a normal registry tool in `my_agent/tools/skills.py` for runtime loading. Wire the registry into `cli.build_loop()` so the parent agent gets the catalog and `load_skill`, while the child agent remains limited to S06 base tools.

**Tech Stack:** Python 3.9+, pytest, existing `AgentLoop`, `ToolRegistry`, `ToolResult`, `AnthropicProvider`, and pytest monkeypatch fixtures.

---

## Post-hoc Status

This plan records the implementation that already exists in the working tree. Checkboxes are marked complete because the TDD cycle and verification were executed before this plan was written. The plan remains useful as a replayable implementation recipe and review artifact.

## File Structure

- Create: `my-agent/my_agent/core/skills.py` — skill metadata model, light frontmatter parser, directory scanner, catalog formatter, safe name lookup.
- Create: `my-agent/my_agent/tools/skills.py` — `LoadSkillTool` implementation.
- Create: `my-agent/tests/test_skills.py` — registry and tool tests.
- Create: `my-agent/tests/test_cli_s07.py` — CLI wiring smoke test without real provider calls.
- Create: `my-agent/skills/code-review/SKILL.md` — small sample skill for manual S07 testing.
- Modify: `my-agent/my_agent/cli.py` — scan skills, inject catalog into parent system prompt, register `load_skill`, update CLI label and prompt.
- Modify: `my-agent/README.md` — document S07 behavior, tool count, and manual prompts.

## Task 1: Skill Registry Red-Green

**Files:**
- Create: `my-agent/tests/test_skills.py`
- Create: `my-agent/my_agent/core/skills.py`

- [x] **Step 1: Write the failing registry tests**

Add tests that define the desired registry behavior before the module exists:

```python
from my_agent.core.skills import SkillRegistry


def write_skill(root, directory: str, content: str) -> None:
    skill_dir = root / directory
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")


def test_skill_registry_scans_manifest_metadata(tmp_path):
    write_skill(
        tmp_path,
        "code-review",
        "---\nname: code-review\ndescription: Review code for bugs.\n---\n# Body\n",
    )

    registry = SkillRegistry.from_directory(tmp_path)

    assert registry.catalog() == "- **code-review**: Review code for bugs."


def test_skill_registry_falls_back_to_directory_name_and_heading(tmp_path):
    write_skill(tmp_path, "python-style", "# Python Style\nKeep functions small.\n")

    registry = SkillRegistry.from_directory(tmp_path)

    assert registry.catalog() == "- **python-style**: Python Style"
```

- [x] **Step 2: Run RED**

Run:

```powershell
cd D:\ai-project\code-agent\my-agent
.\.venv\Scripts\python -m pytest tests/test_skills.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'my_agent.core.skills'`.

- [x] **Step 3: Implement minimal registry**

Create `my-agent/my_agent/core/skills.py` with:

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    content: str


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    closing_index: Optional[int] = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing_index = index
            break
    if closing_index is None:
        return {}, text

    metadata: dict[str, str] = {}
    for line in lines[1:closing_index]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        metadata[key.strip()] = _unquote(value)
    body = "\n".join(lines[closing_index + 1:]).strip()
    return metadata, body


def _description_from_body(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.lstrip("#").strip()
    return ""


class SkillRegistry:
    def __init__(self, skills: list[Skill]):
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise ValueError(f"Duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    @classmethod
    def from_directory(cls, skills_dir: Path) -> "SkillRegistry":
        skills: list[Skill] = []
        if not skills_dir.exists():
            return cls(skills)

        for child in sorted(skills_dir.iterdir()):
            manifest = child / "SKILL.md"
            if not child.is_dir() or not manifest.exists():
                continue

            content = manifest.read_text(encoding="utf-8")
            metadata, body = _parse_frontmatter(content)
            name = metadata.get("name") or child.name
            description = (
                metadata.get("description")
                or _description_from_body(body)
                or _description_from_body(content)
            )
            skills.append(Skill(name=name, description=description, content=content))
        return cls(skills)

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def catalog(self) -> str:
        if not self._skills:
            return "(no skills found)"
        return "\n".join(
            f"- **{skill.name}**: {skill.description}"
            for skill in self._skills.values()
        )
```

- [x] **Step 4: Run GREEN for registry**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_skills.py::test_skill_registry_scans_manifest_metadata tests/test_skills.py::test_skill_registry_falls_back_to_directory_name_and_heading -v
```

Expected: PASS for both registry tests.

## Task 2: LoadSkillTool Red-Green

**Files:**
- Modify: `my-agent/tests/test_skills.py`
- Create: `my-agent/my_agent/tools/skills.py`

- [x] **Step 1: Write failing tool tests**

Extend `tests/test_skills.py` with:

```python
from my_agent.tools.base import ToolResult
from my_agent.tools.skills import LoadSkillTool


def test_load_skill_tool_returns_full_manifest_content(tmp_path):
    content = "---\nname: code-review\ndescription: Review code.\n---\nCheck behavior."
    write_skill(tmp_path, "code-review", content)
    tool = LoadSkillTool(SkillRegistry.from_directory(tmp_path))

    result = tool.run({"name": "code-review"})

    assert result == ToolResult(content=content)


def test_load_skill_tool_rejects_unknown_skill(tmp_path):
    tool = LoadSkillTool(SkillRegistry.from_directory(tmp_path))

    result = tool.run({"name": "missing"})

    assert result.is_error is True
    assert "skill not found" in result.content.lower()
```

- [x] **Step 2: Run RED**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_skills.py::test_load_skill_tool_returns_full_manifest_content -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'my_agent.tools.skills'`.

- [x] **Step 3: Implement minimal tool**

Create `my-agent/my_agent/tools/skills.py` with:

```python
from my_agent.core.skills import SkillRegistry
from my_agent.tools.base import ToolResult


class LoadSkillTool:
    name = "load_skill"
    description = "Load the full content of a skill by name."
    input_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    def __init__(self, registry: SkillRegistry):
        self.registry = registry

    def run(self, input_data: dict) -> ToolResult:
        name = input_data.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolResult(content="Error: missing skill name", is_error=True)

        skill = self.registry.get(name.strip())
        if skill is None:
            return ToolResult(content=f"Error: skill not found: {name}", is_error=True)
        return ToolResult(content=skill.content)
```

- [x] **Step 4: Run GREEN for skill tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_skills.py -v
```

Expected: PASS for registry and tool tests.

## Task 3: CLI Wiring and Sample Skill

**Files:**
- Create: `my-agent/tests/test_cli_s07.py`
- Modify: `my-agent/my_agent/cli.py`
- Create: `my-agent/skills/code-review/SKILL.md`
- Modify: `my-agent/README.md`

- [x] **Step 1: Write failing CLI smoke test**

Create `my-agent/tests/test_cli_s07.py` with:

```python
from my_agent import cli


class DummyProvider:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_build_loop_registers_load_skill_and_injects_catalog(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills" / "code-review"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review code for bugs.\n---\nBody\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    tool_names = [tool["name"] for tool in loop.registry.definitions()]
    assert tool_names == [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "todo_write",
        "task",
        "load_skill",
    ]
    assert "Skills available:" in loop.provider.kwargs["system"]
    assert "- **code-review**: Review code for bugs." in loop.provider.kwargs["system"]
```

- [x] **Step 2: Run RED**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_cli_s07.py -v
```

Expected: FAIL because `load_skill` is not in `loop.registry.definitions()` and the system prompt has no skill catalog.

- [x] **Step 3: Wire skill registry into CLI**

Update `my-agent/my_agent/cli.py` imports:

```python
from my_agent.core.skills import SkillRegistry
from my_agent.tools.skills import LoadSkillTool
```

Inside `build_loop()`, create the registry before the parent provider:

```python
skill_registry = SkillRegistry.from_directory(root / "skills")
```

Add the catalog and loading instruction to the parent system prompt:

```python
system=(
    f"You are a coding agent at {root}. "
    f"Skills available:\n{skill_registry.catalog()}\n"
    "Use load_skill to get full details when a task calls for a listed skill. "
    "Use tools to solve tasks. Destructive operations require approval. "
    "For multi-step tasks, your first tool call must be todo_write. "
    "Update status as you go. "
    "For complex sub-problems, use task to spawn a subagent."
),
```

Register `LoadSkillTool(skill_registry)` only in the parent tool list:

```python
tools=[
    *base_tools,
    TodoWriteTool(),
    TaskTool(
        provider_factory=build_subagent_provider,
        tools=subagent_tools,
        hooks=hooks,
    ),
    LoadSkillTool(skill_registry),
],
```

Update the CLI label and prompt:

```python
print("my-agent s07: Skill Loading")
user_text = input("s07 >> ").strip()
```

- [x] **Step 4: Add sample code-review skill**

Create `my-agent/skills/code-review/SKILL.md` with:

```markdown
---
name: code-review
description: Review code changes for bugs, regressions, and missing tests.
---

# Code Review

Use this skill when asked to review code or inspect a change before merging.

Focus on:

- Bugs and behavioral regressions
- Missing or weak tests
- Security and filesystem safety issues
- Clear file and line references for each finding

Lead with findings ordered by severity. Keep summaries brief and secondary.
```

- [x] **Step 5: Update README**

Add an S07 section that documents:

```markdown
当前 s07 已实现：

- `SkillRegistry` 启动时扫描 `skills/*/SKILL.md`
- system prompt 只注入技能名称和一句话描述，避免把完整规范提前塞进上下文
- `load_skill` 工具按名称返回完整 `SKILL.md` 内容
- 技能通过注册表查找，不接受文件路径，避免路径遍历
- 子代理不开放 `load_skill`，保持 delegated task 的上下文精简
- CLI 默认工具数量为 8：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`、`task`、`load_skill`
```

Add manual prompts:

```text
What skills are available?
Load the code-review skill and follow its instructions
I need to do a code review -- load the relevant skill first
```

- [x] **Step 6: Run GREEN for CLI test**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_cli_s07.py -v
```

Expected: PASS.

## Task 4: Final Verification

**Files:**
- Verify: `my-agent/tests/test_skills.py`
- Verify: `my-agent/tests/test_cli_s07.py`
- Verify: `my-agent/my_agent/cli.py`
- Verify: `my-agent/README.md`

- [x] **Step 1: Run S07 focused tests**

Run:

```powershell
cd D:\ai-project\code-agent\my-agent
.\.venv\Scripts\python -m pytest tests/test_skills.py tests/test_cli_s07.py -v
```

Expected: `5 passed`.

- [x] **Step 2: Run full regression suite**

Run:

```powershell
.\.venv\Scripts\python -m pytest -v
```

Expected: all tests pass. Observed during implementation: `48 passed`.

- [x] **Step 3: Run CLI smoke without model call**

Run:

```powershell
.\.venv\Scripts\python -c "from my_agent.cli import build_loop; loop = build_loop(); print('tool_count=' + str(len(loop.registry.definitions()))); print(loop.provider.system.split('Use load_skill')[0])"
```

Expected:

```text
tool_count=8
You are a coding agent at D:\ai-project\code-agent\my-agent. Skills available:
- **code-review**: Review code changes for bugs, regressions, and missing tests.
```

- [x] **Step 4: Check diff whitespace**

Run:

```powershell
cd D:\ai-project\code-agent
git diff --check -- my-agent
```

Expected: exit code `0`. CRLF conversion warnings are acceptable on this Windows workspace because they do not indicate whitespace errors in the diff.
