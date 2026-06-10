# S08 Context Compact Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add S08 context compaction to `my-agent`: cheap message transforms before each model call, provider-backed history summaries, a manual `compact` tool, and one reactive retry for prompt-too-long errors.

**Architecture:** Create `my_agent/core/compaction.py` for pure compaction functions and `CompactionManager`; create `my_agent/tools/compact.py` for the registry tool; extend `AgentLoop` with optional compaction hooks while preserving S01-S07 behavior when compaction is absent. Wire compaction only into the parent CLI loop, keeping subagents limited to the existing five base tools.

**Tech Stack:** Python 3.9+, pytest, dataclasses, pathlib, json, re, existing `AgentLoop`, `ChatProvider`, `ModelResponse`, `ToolCall`, `ToolResult`, `FakeProvider`, and CLI monkeypatch tests.

---

## Scope Check

This plan implements one cohesive subsystem: S08 context compaction. It does not include S09 memory or production Claude Code features such as read-file restoration, session memory compact, or contextCollapse.

## File Structure

- Create: `my-agent/my_agent/core/compaction.py` — message helpers, zero-API compaction functions, transcript/output persistence, summary compaction manager.
- Create: `my-agent/my_agent/tools/compact.py` — `CompactTool` declaration and marker result.
- Create: `my-agent/tests/test_compaction.py` — pure function and manager tests.
- Modify: `my-agent/my_agent/core/loop.py` — optional compaction integration, manual compact handling, reactive retry.
- Modify: `my-agent/tests/test_agent_loop.py` — loop-level compaction behavior tests.
- Modify: `my-agent/my_agent/cli.py` — parent loop compaction manager, summary provider, `compact` tool registration, S08 label.
- Modify: `my-agent/tests/test_cli_s07.py` — S08 CLI smoke assertions and subagent exclusion coverage.
- Modify: `my-agent/README.md` — document S08 behavior and prompts.

## Task 1: Pure Compaction Helpers

**Files:**
- Create: `my-agent/tests/test_compaction.py`
- Create: `my-agent/my_agent/core/compaction.py`

- [ ] **Step 1: Write failing tests for helper behavior**

Create `my-agent/tests/test_compaction.py` with:

```python
from pathlib import Path

from my_agent.core.compaction import (
    CompactionConfig,
    estimate_size,
    micro_compact,
    snip_compact,
    tool_result_budget,
)


def user_tool_result(tool_id: str, content: str) -> dict:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": content,
                "is_error": False,
            }
        ],
    }


def assistant_tool_use(tool_id: str, name: str = "read_file") -> dict:
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {"path": "README.md"},
            }
        ],
    }


def test_estimate_size_counts_message_text():
    messages = [{"role": "user", "content": "hello"}]

    assert estimate_size(messages) >= len("hello")


def test_tool_result_budget_persists_large_results(tmp_path):
    messages = [
        user_tool_result("toolu/unsafe:id", "x" * 80),
        user_tool_result("small", "ok"),
    ]
    output_dir = tmp_path / ".task_outputs" / "tool-results"

    result = tool_result_budget(
        messages,
        output_dir=output_dir,
        max_bytes=20,
        persist_threshold_bytes=30,
    )

    block = result[0]["content"][0]
    assert "<persisted-output>" in block["content"]
    assert "Preview:" in block["content"]
    assert "x" * 20 in block["content"]
    persisted = list(output_dir.glob("*.txt"))
    assert len(persisted) == 1
    assert persisted[0].read_text(encoding="utf-8") == "x" * 80
    assert "/" not in persisted[0].name
    assert ":" not in persisted[0].name


def test_snip_compact_keeps_tool_use_with_tool_result_boundary():
    messages = [{"role": "user", "content": "head"}]
    for i in range(6):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"a{i}"}]})
        messages.append({"role": "user", "content": f"u{i}"})
    messages.insert(2, assistant_tool_use("toolu_keep"))
    messages.insert(3, user_tool_result("toolu_keep", "result"))

    compacted = snip_compact(messages, max_messages=6, keep_head=3)

    assert compacted[2]["content"][0]["type"] == "tool_use"
    assert compacted[3]["content"][0]["type"] == "tool_result"
    assert any(
        isinstance(message.get("content"), str)
        and message["content"].startswith("[snipped ")
        for message in compacted
    )


def test_micro_compact_replaces_old_large_tool_results_only():
    messages = [
        user_tool_result("old-big", "a" * 200),
        user_tool_result("old-small", "tiny"),
        user_tool_result("recent", "b" * 200),
    ]

    result = micro_compact(messages, keep_recent_tool_results=1, min_content_chars=120)

    assert result[0]["content"][0]["content"] == "[Earlier tool result compacted. Re-run if needed.]"
    assert result[1]["content"][0]["content"] == "tiny"
    assert result[2]["content"][0]["content"] == "b" * 200
```

- [ ] **Step 2: Run RED for helper tests**

Run:

```powershell
cd D:\ai-project\code-agent\my-agent
.\.venv\Scripts\python -m pytest tests/test_compaction.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'my_agent.core.compaction'`.

- [ ] **Step 3: Implement pure helpers**

Create `my-agent/my_agent/core/compaction.py` with:

```python
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from my_agent.core.messages import ModelResponse
from my_agent.providers.base import ChatProvider


COMPACT_TOOL_RESULT = "<compact requested>"


@dataclass(frozen=True)
class CompactionConfig:
    max_messages: int = 50
    keep_head_messages: int = 3
    keep_recent_tool_results: int = 3
    tool_result_budget_bytes: int = 200_000
    persist_threshold_bytes: int = 30_000
    persisted_preview_chars: int = 2_000
    auto_compact_threshold_chars: int = 50_000
    max_auto_failures: int = 3
    max_reactive_retries: int = 1
    reactive_tail_messages: int = 5


def estimate_size(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, ensure_ascii=False, default=str))


def _block_type(block: Any) -> Optional[str]:
    if isinstance(block, dict):
        return block.get("type")
    return getattr(block, "type", None)


def message_has_tool_use(message: dict[str, Any]) -> bool:
    if message.get("role") != "assistant":
        return False
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(_block_type(block) == "tool_use" for block in content)


def is_tool_result_message(message: dict[str, Any]) -> bool:
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


def _tool_result_blocks(messages: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any]]]:
    blocks: list[tuple[int, int, dict[str, Any]]] = []
    for message_index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "tool_result":
                blocks.append((message_index, block_index, block))
    return blocks


def _safe_tool_result_filename(tool_use_id: Any) -> str:
    raw = str(tool_use_id or "unknown")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return safe or "unknown"


def _persist_large_output(
    output_dir: Path,
    tool_use_id: Any,
    output: str,
    preview_chars: int,
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{_safe_tool_result_filename(tool_use_id)}.txt"
    suffix = 1
    while path.exists() and path.read_text(encoding="utf-8") != output:
        path = output_dir / f"{_safe_tool_result_filename(tool_use_id)}-{suffix}.txt"
        suffix += 1
    if not path.exists():
        path.write_text(output, encoding="utf-8")
    preview = output[:preview_chars]
    return (
        "<persisted-output>\n"
        f"Full output: {path}\n"
        "Preview:\n"
        f"{preview}\n"
        "</persisted-output>"
    )


def tool_result_budget(
    messages: list[dict[str, Any]],
    output_dir: Path,
    max_bytes: int = 200_000,
    persist_threshold_bytes: int = 30_000,
    preview_chars: int = 2_000,
) -> list[dict[str, Any]]:
    if not messages:
        return messages
    last = messages[-1]
    if last.get("role") != "user" or not isinstance(last.get("content"), list):
        return messages

    blocks = [
        (index, block)
        for index, block in enumerate(last["content"])
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    total = sum(len(str(block.get("content", ""))) for _, block in blocks)
    if total <= max_bytes:
        return messages

    ranked = sorted(
        blocks,
        key=lambda item: len(str(item[1].get("content", ""))),
        reverse=True,
    )
    for _, block in ranked:
        if total <= max_bytes:
            break
        content = str(block.get("content", ""))
        if len(content) <= persist_threshold_bytes:
            continue
        block["content"] = _persist_large_output(
            output_dir=output_dir,
            tool_use_id=block.get("tool_use_id"),
            output=content,
            preview_chars=preview_chars,
        )
        total = sum(len(str(block.get("content", ""))) for _, block in blocks)
    return messages


def snip_compact(
    messages: list[dict[str, Any]],
    max_messages: int = 50,
    keep_head: int = 3,
) -> list[dict[str, Any]]:
    if len(messages) <= max_messages:
        return messages
    keep_tail = max_messages - keep_head
    head_end = keep_head
    tail_start = len(messages) - keep_tail

    if head_end > 0 and message_has_tool_use(messages[head_end - 1]):
        while head_end < len(messages) and is_tool_result_message(messages[head_end]):
            head_end += 1

    if (
        0 < tail_start < len(messages)
        and is_tool_result_message(messages[tail_start])
        and message_has_tool_use(messages[tail_start - 1])
    ):
        tail_start -= 1

    if head_end >= tail_start:
        return messages
    snipped = tail_start - head_end
    placeholder = {
        "role": "user",
        "content": f"[snipped {snipped} messages from conversation middle]",
    }
    return messages[:head_end] + [placeholder] + messages[tail_start:]


def micro_compact(
    messages: list[dict[str, Any]],
    keep_recent_tool_results: int = 3,
    min_content_chars: int = 120,
) -> list[dict[str, Any]]:
    tool_results = _tool_result_blocks(messages)
    if len(tool_results) <= keep_recent_tool_results:
        return messages
    for _, _, block in tool_results[:-keep_recent_tool_results]:
        if len(str(block.get("content", ""))) > min_content_chars:
            block["content"] = "[Earlier tool result compacted. Re-run if needed.]"
    return messages
```

- [ ] **Step 4: Run GREEN for helper tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_compaction.py -v
```

Expected: PASS for the helper tests written in Step 1.

- [ ] **Step 5: Commit Task 1**

Run:

```powershell
git add my-agent/tests/test_compaction.py my-agent/my_agent/core/compaction.py
git commit -m "feat: add context compaction helpers"
```

Expected: commit succeeds and includes only the compaction helper module and its tests.

## Task 2: CompactionManager Summary and Reactive Compact

**Files:**
- Modify: `my-agent/tests/test_compaction.py`
- Modify: `my-agent/my_agent/core/compaction.py`

- [ ] **Step 1: Write failing manager tests**

Append to `my-agent/tests/test_compaction.py`:

```python
from my_agent.core.compaction import CompactionManager
from my_agent.core.messages import ModelResponse
from my_agent.providers.fake import FakeProvider


def test_compact_history_writes_transcript_and_uses_summary_provider(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="summary text")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)
    messages = [{"role": "user", "content": "original task"}]

    compacted = manager.compact_history(messages, focus="current bug")

    assert compacted == [{"role": "user", "content": "[Compacted]\n\nsummary text"}]
    transcripts = list((tmp_path / ".transcripts").glob("*.jsonl"))
    assert len(transcripts) == 1
    assert "original task" in transcripts[0].read_text(encoding="utf-8")
    assert "current bug" in summary_provider.messages_seen[-1]["content"]


def test_compact_history_uses_empty_summary_placeholder(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)

    compacted = manager.compact_history([{"role": "user", "content": "hello"}])

    assert compacted == [{"role": "user", "content": "[Compacted]\n\n(empty summary)"}]


def test_preprocess_runs_budget_snip_micro_then_auto_compact(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="auto summary")])
    config = CompactionConfig(
        max_messages=6,
        keep_head_messages=2,
        keep_recent_tool_results=1,
        tool_result_budget_bytes=40,
        persist_threshold_bytes=20,
        auto_compact_threshold_chars=100,
    )
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider, config=config)
    messages = [
        {"role": "user", "content": "start"},
        user_tool_result("big-old", "x" * 80),
        {"role": "assistant", "content": [{"type": "text", "text": "middle"}]},
        user_tool_result("recent", "y" * 80),
        {"role": "assistant", "content": [{"type": "text", "text": "tail"}]},
        {"role": "user", "content": "tail user"},
    ]

    result = manager.preprocess(messages)

    assert result == [{"role": "user", "content": "[Compacted]\n\nauto summary"}]
    assert list((tmp_path / ".transcripts").glob("*.jsonl"))
    assert list((tmp_path / ".task_outputs" / "tool-results").glob("*.txt"))


def test_reactive_compact_writes_summary_and_keeps_safe_tail(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="reactive summary")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)
    messages = [{"role": "user", "content": f"message {index}"} for index in range(8)]

    result = manager.reactive_compact(messages)

    assert result[0] == {"role": "user", "content": "[Reactive compact]\n\nreactive summary"}
    assert result[-1] == {"role": "user", "content": "message 7"}
    assert len(result) == 6


def test_reactive_compact_limit_allows_only_configured_retries(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="summary")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)

    assert manager.can_reactive_retry() is True
    manager.record_reactive_retry()
    assert manager.can_reactive_retry() is False


def test_is_prompt_too_long_matches_common_error_text(tmp_path):
    manager = CompactionManager(
        root=tmp_path,
        summary_provider=FakeProvider([ModelResponse(final_text="summary")]),
    )

    assert manager.is_prompt_too_long(RuntimeError("prompt_too_long")) is True
    assert manager.is_prompt_too_long(RuntimeError("too many tokens")) is True
    assert manager.is_prompt_too_long(RuntimeError("network down")) is False


class FailingSummaryProvider:
    def __init__(self):
        self.calls = 0

    def create_message(self, messages, tools):
        self.calls += 1
        raise RuntimeError("summary failed")


def test_preprocess_skips_auto_compact_after_consecutive_failures(tmp_path):
    summary_provider = FailingSummaryProvider()
    config = CompactionConfig(auto_compact_threshold_chars=1, max_auto_failures=2)
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider, config=config)
    messages = [{"role": "user", "content": "large enough"}]

    assert manager.preprocess(messages) == messages
    assert manager.preprocess(messages) == messages
    assert manager.preprocess(messages) == messages
    assert summary_provider.calls == 2
```

- [ ] **Step 2: Run RED for manager tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_compaction.py -v
```

Expected: FAIL with `ImportError` or `AttributeError` for missing `CompactionManager`.

- [ ] **Step 3: Implement `CompactionManager`**

Append this implementation to `my-agent/my_agent/core/compaction.py`:

```python
class CompactionManager:
    def __init__(
        self,
        root: Path,
        summary_provider: ChatProvider,
        config: Optional[CompactionConfig] = None,
    ):
        self.root = root
        self.summary_provider = summary_provider
        self.config = config or CompactionConfig()
        self.auto_failures = 0
        self.reactive_retries = 0

    @property
    def transcript_dir(self) -> Path:
        return self.root / ".transcripts"

    @property
    def tool_results_dir(self) -> Path:
        return self.root / ".task_outputs" / "tool-results"

    def preprocess(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        messages = tool_result_budget(
            messages,
            output_dir=self.tool_results_dir,
            max_bytes=self.config.tool_result_budget_bytes,
            persist_threshold_bytes=self.config.persist_threshold_bytes,
            preview_chars=self.config.persisted_preview_chars,
        )
        messages = snip_compact(
            messages,
            max_messages=self.config.max_messages,
            keep_head=self.config.keep_head_messages,
        )
        messages = micro_compact(
            messages,
            keep_recent_tool_results=self.config.keep_recent_tool_results,
        )
        if estimate_size(messages) > self.config.auto_compact_threshold_chars:
            if self.auto_failures >= self.config.max_auto_failures:
                return messages
            try:
                messages = self.compact_history(messages)
                self.auto_failures = 0
            except Exception:
                self.auto_failures += 1
                return messages
        return messages

    def write_transcript(self, messages: list[dict[str, Any]]) -> Path:
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        path = self.transcript_dir / f"transcript_{int(time.time() * 1000)}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for message in messages:
                handle.write(json.dumps(message, ensure_ascii=False, default=str))
                handle.write("\n")
        return path

    def summarize_history(
        self,
        messages: list[dict[str, Any]],
        focus: str = "",
    ) -> str:
        conversation = json.dumps(messages, ensure_ascii=False, default=str)
        focus_text = f"\nFocus: {focus}\n" if focus else "\n"
        prompt = (
            "Summarize this coding-agent conversation so work can continue.\n"
            "Preserve: current goal, key findings and decisions, files read or changed, "
            "remaining work, and user constraints."
            f"{focus_text}\n"
            f"{conversation[:80_000]}"
        )
        response = self.summary_provider.create_message(
            [{"role": "user", "content": prompt}],
            tools=[],
        )
        return response.final_text.strip() or "(empty summary)"

    def compact_history(
        self,
        messages: list[dict[str, Any]],
        focus: str = "",
    ) -> list[dict[str, Any]]:
        self.write_transcript(messages)
        summary = self.summarize_history(messages, focus=focus)
        return [{"role": "user", "content": f"[Compacted]\n\n{summary}"}]

    def reactive_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.write_transcript(messages)
        summary = self.summarize_history(messages)
        tail_start = max(0, len(messages) - self.config.reactive_tail_messages)
        if (
            0 < tail_start < len(messages)
            and is_tool_result_message(messages[tail_start])
            and message_has_tool_use(messages[tail_start - 1])
        ):
            tail_start -= 1
        return [
            {"role": "user", "content": f"[Reactive compact]\n\n{summary}"},
            *messages[tail_start:],
        ]

    def can_reactive_retry(self) -> bool:
        return self.reactive_retries < self.config.max_reactive_retries

    def record_reactive_retry(self) -> None:
        self.reactive_retries += 1

    def reset_reactive_retries(self) -> None:
        self.reactive_retries = 0

    def is_prompt_too_long(self, exc: BaseException) -> bool:
        text = str(exc).lower()
        return "prompt_too_long" in text or "too many tokens" in text
```

- [ ] **Step 4: Run GREEN for manager tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_compaction.py -v
```

Expected: PASS for all compaction tests.

- [ ] **Step 5: Commit Task 2**

Run:

```powershell
git add my-agent/tests/test_compaction.py my-agent/my_agent/core/compaction.py
git commit -m "feat: add compaction manager"
```

Expected: commit succeeds.

## Task 3: CompactTool

**Files:**
- Create: `my-agent/my_agent/tools/compact.py`
- Create: `my-agent/tests/test_compact_tool.py`

- [ ] **Step 1: Write failing tool tests**

Create `my-agent/tests/test_compact_tool.py` with:

```python
from my_agent.core.compaction import COMPACT_TOOL_RESULT
from my_agent.tools.base import ToolResult
from my_agent.tools.compact import CompactTool


def test_compact_tool_returns_compact_marker():
    tool = CompactTool()

    result = tool.run({"focus": "current bug"})

    assert result == ToolResult(content=COMPACT_TOOL_RESULT)


def test_compact_tool_definition_accepts_optional_focus():
    assert CompactTool.name == "compact"
    assert CompactTool.input_schema == {
        "type": "object",
        "properties": {"focus": {"type": "string"}},
    }
```

- [ ] **Step 2: Run RED**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_compact_tool.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'my_agent.tools.compact'`.

- [ ] **Step 3: Implement `CompactTool`**

Create `my-agent/my_agent/tools/compact.py` with:

```python
from my_agent.core.compaction import COMPACT_TOOL_RESULT
from my_agent.tools.base import ToolResult


class CompactTool:
    name = "compact"
    description = "Summarize earlier conversation to free context space."
    input_schema = {
        "type": "object",
        "properties": {"focus": {"type": "string"}},
    }

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=COMPACT_TOOL_RESULT)
```

- [ ] **Step 4: Run GREEN**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_compact_tool.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit Task 3**

Run:

```powershell
git add my-agent/my_agent/tools/compact.py my-agent/tests/test_compact_tool.py
git commit -m "feat: add compact tool"
```

Expected: commit succeeds.

## Task 4: AgentLoop Compaction Integration

**Files:**
- Modify: `my-agent/my_agent/core/loop.py`
- Modify: `my-agent/tests/test_agent_loop.py`

- [ ] **Step 1: Add loop test doubles and failing tests**

Append to `my-agent/tests/test_agent_loop.py`:

```python
class PromptTooLongProvider:
    def __init__(self):
        self.calls = 0
        self.messages_seen = []

    def create_message(self, messages, tools):
        self.calls += 1
        self.messages_seen = [dict(message) for message in messages]
        if self.calls == 1:
            raise RuntimeError("prompt_too_long")
        return ModelResponse(final_text="done")


class AlwaysPromptTooLongProvider:
    def create_message(self, messages, tools):
        raise RuntimeError("prompt_too_long")


class RecordingCompaction:
    def __init__(self):
        self.preprocess_calls = 0
        self.compact_calls = []
        self.reactive_calls = 0
        self.reactive_retries = 0

    def preprocess(self, messages):
        self.preprocess_calls += 1
        messages.append({"role": "user", "content": "preprocessed"})
        return messages

    def compact_history(self, messages, focus=""):
        self.compact_calls.append(focus)
        return [{"role": "user", "content": "[Compacted]\n\nsummary"}]

    def reactive_compact(self, messages):
        self.reactive_calls += 1
        return [{"role": "user", "content": "[Reactive compact]\n\nsummary"}]

    def can_reactive_retry(self):
        return self.reactive_retries < 1

    def record_reactive_retry(self):
        self.reactive_retries += 1

    def reset_reactive_retries(self):
        self.reactive_retries = 0

    def is_prompt_too_long(self, exc):
        return "prompt_too_long" in str(exc)


def test_agent_loop_runs_compaction_before_provider_call():
    provider = FakeProvider([ModelResponse(final_text="done")])
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    result = loop.run("hello")

    assert result.final_text == "done"
    assert compaction.preprocess_calls == 1
    assert provider.messages_seen[-1] == {"role": "user", "content": "preprocessed"}


def test_agent_loop_compact_tool_triggers_history_compaction():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_compact", name="compact", input={"focus": "bug"})
        ]),
        ModelResponse(final_text="done"),
    ])
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[StaticTool(name="compact", content="<compact requested>")], compaction=compaction)

    result = loop.run("please compact")

    assert result.final_text == "done"
    assert compaction.compact_calls == ["bug"]
    assert provider.messages_seen[-3] == {"role": "user", "content": "[Compacted]\n\nsummary"}
    assert provider.messages_seen[-2]["role"] == "assistant"
    assert provider.messages_seen[-2]["content"][0]["id"] == "toolu_compact"
    assert provider.messages_seen[-1]["role"] == "user"
    assert provider.messages_seen[-1]["content"][0]["tool_use_id"] == "toolu_compact"
    assert "Compacted" in provider.messages_seen[-1]["content"][0]["content"]


def test_agent_loop_reactive_compacts_and_retries_prompt_too_long():
    provider = PromptTooLongProvider()
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    result = loop.run("large context")

    assert result.final_text == "done"
    assert provider.calls == 2
    assert compaction.reactive_calls == 1
    assert provider.messages_seen == [{"role": "user", "content": "[Reactive compact]\n\nsummary"}]


def test_agent_loop_reraises_prompt_too_long_after_reactive_retry_limit():
    provider = AlwaysPromptTooLongProvider()
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    try:
        loop.run("large context")
    except RuntimeError as exc:
        assert "prompt_too_long" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")
```

- [ ] **Step 2: Run RED for loop integration**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_agent_loop.py::test_agent_loop_runs_compaction_before_provider_call tests/test_agent_loop.py::test_agent_loop_compact_tool_triggers_history_compaction tests/test_agent_loop.py::test_agent_loop_reactive_compacts_and_retries_prompt_too_long tests/test_agent_loop.py::test_agent_loop_reraises_prompt_too_long_after_reactive_retry_limit -v
```

Expected: FAIL because `AgentLoop.__init__()` does not accept `compaction`.

- [ ] **Step 3: Update `AgentLoop.__init__`**

Modify `my-agent/my_agent/core/loop.py` imports and constructor:

```python
from typing import Any, Optional

from my_agent.core.compaction import COMPACT_TOOL_RESULT, CompactionManager
```

Change constructor to:

```python
class AgentLoop:
    def __init__(
        self,
        provider: ChatProvider,
        tools: list[Tool],
        hooks: Optional[HookRegistry] = None,
        compaction: Optional[CompactionManager] = None,
    ):
        self.provider = provider
        self.registry = ToolRegistry(tools)
        self.hooks = hooks or HookRegistry()
        self.compaction = compaction
```

- [ ] **Step 4: Add preprocess and reactive retry around provider call**

Replace the direct provider call inside `run()` with:

```python
            if self.compaction is not None:
                messages[:] = self.compaction.preprocess(messages)

            try:
                response = self.provider.create_message(messages, tool_defs)
                if self.compaction is not None:
                    self.compaction.reset_reactive_retries()
            except Exception as exc:
                if (
                    self.compaction is not None
                    and self.compaction.is_prompt_too_long(exc)
                    and self.compaction.can_reactive_retry()
                ):
                    messages[:] = self.compaction.reactive_compact(messages)
                    self.compaction.record_reactive_retry()
                    continue
                raise
```

Keep `model_turns += 1` immediately after a successful provider call.

- [ ] **Step 5: Add manual compact handling in tool loop**

Inside the `for tool_call in response.tool_calls:` loop, before hooks and registry execution, add:

```python
                if tool_call.name == "compact" and self.compaction is not None:
                    focus = tool_call.input.get("focus", "")
                    current_assistant_message = messages[-1]
                    messages[:] = (
                        self.compaction.compact_history(messages[:-1], focus=focus)
                        + [current_assistant_message]
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,
                        "content": "[Compacted. Conversation history has been summarized.]",
                        "is_error": False,
                    })
                    continue
```

This keeps the tool call visible through the existing assistant message append, then replaces prior history with summary before appending the compact tool result.

- [ ] **Step 6: Run GREEN for loop integration**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_agent_loop.py -v
```

Expected: PASS for all agent loop tests.

- [ ] **Step 7: Commit Task 4**

Run:

```powershell
git add my-agent/my_agent/core/loop.py my-agent/tests/test_agent_loop.py
git commit -m "feat: integrate compaction into agent loop"
```

Expected: commit succeeds.

## Task 5: CLI Wiring and README

**Files:**
- Modify: `my-agent/my_agent/cli.py`
- Modify: `my-agent/tests/test_cli_s07.py`
- Modify: `my-agent/README.md`

- [ ] **Step 1: Write failing CLI tests**

Modify `my-agent/tests/test_cli_s07.py`.

Update the expected parent tool names in `test_build_loop_registers_load_skill_and_injects_catalog` to:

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
    ]
```

Add a summary provider assertion:

```python
    assert loop.compaction is not None
    assert loop.compaction.summary_provider.kwargs["system"] == (
        "Summarize compacted coding-agent context. Respond with text only."
    )
```

Update `test_build_loop_keeps_load_skill_out_of_subagent_tools` to also assert `compact` is absent:

```python
    assert "compact" not in child_tool_names
```

- [ ] **Step 2: Run RED for CLI tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_cli_s07.py -v
```

Expected: FAIL because parent tools do not include `compact` and `loop.compaction` is `None`.

- [ ] **Step 3: Wire compaction into CLI**

Modify imports in `my-agent/my_agent/cli.py`:

```python
from my_agent.core.compaction import CompactionManager
from my_agent.tools.compact import CompactTool
```

Inside `build_loop()`, after the parent provider creation, add:

```python
    summary_provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system="Summarize compacted coding-agent context. Respond with text only.",
    )
    compaction = CompactionManager(root=root, summary_provider=summary_provider)
```

Add `CompactTool()` after `LoadSkillTool(skill_registry)` in the parent tools list:

```python
            LoadSkillTool(skill_registry),
            CompactTool(),
```

Pass compaction into the parent loop:

```python
        hooks=hooks,
        compaction=compaction,
```

Update CLI label and prompt:

```python
    print("my-agent s08: Context Compact")
    ...
            user_text = input("s08 >> ").strip()
```

- [ ] **Step 4: Update README**

Add this section after the S07 section in `my-agent/README.md`:

```markdown
当前 s08 已实现：

- 每轮模型调用前运行 context compaction 预处理：大工具结果落盘、消息中段裁剪、旧工具结果占位
- 超过上下文估算阈值时通过 summary provider 生成摘要，并把完整 transcript 保存到 `.transcripts/`
- `compact` 工具支持模型主动压缩历史
- prompt-too-long 类错误会触发一次 reactive compact 重试
- 大工具输出会保存到 `.task_outputs/tool-results/`，上下文中保留预览和路径标记
- 子代理不开放 `compact`，继续保持短生命周期和精简工具集
- CLI 默认工具数量为 9：`bash`、`read_file`、`write_file`、`edit_file`、`glob`、`todo_write`、`task`、`load_skill`、`compact`
```

Add these manual prompts to the prompt list:

```text
Read README.md, then read pyproject.toml, then compact the conversation
Use compact with focus "current implementation state"
Read every file under my_agent/tools, then summarize what changed
```

- [ ] **Step 5: Run GREEN for CLI tests**

Run:

```powershell
.\.venv\Scripts\python -m pytest tests/test_cli_s07.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit Task 5**

Run:

```powershell
git add my-agent/my_agent/cli.py my-agent/tests/test_cli_s07.py my-agent/README.md
git commit -m "feat: wire s08 compaction into cli"
```

Expected: commit succeeds.

## Task 6: Final Verification and Review

**Files:**
- Verify all S08 files and regression suite.

- [ ] **Step 1: Run focused S08 tests**

Run:

```powershell
cd D:\ai-project\code-agent\my-agent
.\.venv\Scripts\python -m pytest tests/test_compaction.py tests/test_compact_tool.py tests/test_cli_s07.py -v
```

Expected: all focused tests pass.

- [ ] **Step 2: Run full regression suite**

Run:

```powershell
.\.venv\Scripts\python -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 3: Run CLI smoke without model call**

Run:

```powershell
.\.venv\Scripts\python -c "from my_agent.cli import build_loop; loop = build_loop(); print('tool_count=' + str(len(loop.registry.definitions()))); print([tool['name'] for tool in loop.registry.definitions()]); print(loop.compaction is not None)"
```

Expected:

```text
tool_count=9
['bash', 'read_file', 'write_file', 'edit_file', 'glob', 'todo_write', 'task', 'load_skill', 'compact']
True
```

- [ ] **Step 4: Run whitespace check**

Run:

```powershell
cd D:\ai-project\code-agent
git diff --check -- my-agent
```

Expected: exit code `0`. CRLF conversion warnings are acceptable on this Windows workspace because they do not indicate whitespace errors in the diff.

- [ ] **Step 5: Request code review**

Use the `requesting-code-review` skill or perform an inline review if subagent spawning is not explicitly authorized by the current tool policy. Review must check:

- `compact` is parent-only and absent from subagent tools.
- prompt-too-long retry is bounded.
- transcript and persisted output paths stay inside `root`.
- all S01-S07 tests still pass.

- [ ] **Step 6: Fix review findings**

For each Critical or Important finding, write a failing test first, run it RED, implement the fix, run it GREEN, then rerun the full suite.

- [ ] **Step 7: Commit final review fixes if any**

If review fixes changed files, run:

```powershell
git add my-agent
git commit -m "fix: address s08 compaction review"
```

Expected: commit succeeds only if there are review fix changes.
