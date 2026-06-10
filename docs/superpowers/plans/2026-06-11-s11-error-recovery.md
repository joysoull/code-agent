# S11 Error Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add S11 error recovery for max-token truncation, prompt-too-long recovery, and transient 429/529 retry behavior.

**Architecture:** Extend the provider boundary with request-scoped `max_tokens` and `model` controls, then add a focused `RecoveryConfig`/`RecoveryState`/`with_retry()` module. `AgentLoop` keeps its existing S08/S09/S10 request preparation order, then wraps provider calls through recovery and handles `max_tokens` before appending assistant output.

**Tech Stack:** Python 3.9, pytest, dataclasses, random, time, existing provider/loop abstractions.

---

## File Structure

- Create: `my-agent/my_agent/core/recovery.py`
  - Owns S11 constants, state, retry delay, transient error classification, and retry wrapper.
- Create: `my-agent/tests/test_recovery.py`
  - Unit tests for delay math, retry behavior, fallback model switching, non-transient errors, and retry exhaustion.
- Modify: `my-agent/my_agent/core/messages.py`
  - Adds `stop_reason` to `ModelResponse`.
- Modify: `my-agent/my_agent/providers/base.py`
  - Adds optional `max_tokens` and `model` parameters to `ChatProvider.create_message()`.
- Modify: `my-agent/my_agent/providers/fake.py`
  - Accepts and records request-scoped `max_tokens` and `model` for loop tests.
- Modify: `my-agent/my_agent/providers/anthropic.py`
  - Forwards request-scoped `max_tokens`, supports per-call model override, maps SDK `stop_reason`.
- Modify: `my-agent/tests/test_anthropic_provider.py`
  - Tests provider boundary changes.
- Modify: `my-agent/my_agent/core/loop.py`
  - Adds recovery config/state, transient retry wrapper, prompt-too-long state, max-token escalation, and continuation prompt path.
- Modify: `my-agent/tests/test_agent_loop.py`
  - Tests S11 loop integration.
- Modify: `my-agent/my_agent/cli.py`
  - Wires `RecoveryConfig`, reads `FALLBACK_MODEL_ID`, updates S11 title/prompt.
- Modify: `my-agent/tests/test_cli_s07.py`
  - Tests CLI S11 wiring while preserving previous S07-S10 checks.
- Modify: `README.md`
  - Adds S11 and `FALLBACK_MODEL_ID` note.
- Modify: `my-agent/README.md`
  - Adds S09-S11 sections and `FALLBACK_MODEL_ID` note.

Existing untracked files in `my-agent/s05_demo.py`, `my-agent/s05_demo_test.py`, `my-agent/test.py`, and `my-agent/test.txt` are unrelated and must not be staged or modified.

---

### Task 1: Provider Boundary And Response Metadata

**Files:**
- Modify: `my-agent/tests/test_anthropic_provider.py`
- Modify: `my-agent/my_agent/core/messages.py`
- Modify: `my-agent/my_agent/providers/base.py`
- Modify: `my-agent/my_agent/providers/fake.py`
- Modify: `my-agent/my_agent/providers/anthropic.py`

- [ ] **Step 1: Add failing provider tests**

Update `FakeMessages.create()` in `my-agent/tests/test_anthropic_provider.py` so the fake SDK response includes `stop_reason`:

```python
    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="tool_use",
            content=[
                SimpleNamespace(type="text", text="I will inspect the workspace."),
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_1",
                    name="bash",
                    input={"command": "pwd"},
                ),
            ],
        )
```

Add these assertions to `test_anthropic_provider_converts_text_and_tool_use_blocks()`:

```python
    assert client.messages.calls[0]["max_tokens"] == 8000
    assert response.stop_reason == "tool_use"
```

Append this test to `my-agent/tests/test_anthropic_provider.py`:

```python
def test_anthropic_provider_accepts_request_scoped_max_tokens_and_model():
    client = FakeClient()
    provider = AnthropicProvider(
        model="primary-model",
        client=client,
        system="test system",
    )

    provider.create_message(
        messages=[{"role": "user", "content": "continue"}],
        tools=[],
        max_tokens=64000,
        model="fallback-model",
    )

    assert client.messages.calls[0]["model"] == "fallback-model"
    assert client.messages.calls[0]["max_tokens"] == 64000
    assert provider.model == "primary-model"
```

- [ ] **Step 2: Run provider tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_anthropic_provider.py -q
```

Working directory: `my-agent`

Expected: FAIL with `TypeError: create_message() got an unexpected keyword argument 'max_tokens'` or `AttributeError: 'ModelResponse' object has no attribute 'stop_reason'`.

- [ ] **Step 3: Add response metadata and provider request controls**

In `my-agent/my_agent/core/messages.py`, change `ModelResponse` to include `stop_reason`:

```python
@dataclass(frozen=True)
class ModelResponse:
    """Single normalized model response."""

    content: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
    stop_reason: str = ""
```

In `my-agent/my_agent/providers/base.py`, update imports and protocol signature:

```python
from typing import Any, Optional, Protocol
```

```python
    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_context: str = "",
        max_tokens: int = 8000,
        model: Optional[str] = None,
    ) -> ModelResponse:
```

In `my-agent/my_agent/providers/fake.py`, update fields and signature:

```python
    def __init__(self, responses: list[ModelResponse]):
        self._responses = list(responses)
        self.messages_seen: list[dict[str, Any]] = []
        self.system_contexts_seen: list[str] = []
        self.max_tokens_seen: list[int] = []
        self.models_seen: list[str | None] = []
```

```python
    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_context: str = "",
        max_tokens: int = 8000,
        model: str | None = None,
    ) -> ModelResponse:
        self.messages_seen = [dict(message) for message in messages]
        self.system_contexts_seen.append(system_context)
        self.max_tokens_seen.append(max_tokens)
        self.models_seen.append(model)
        if not self._responses:
            raise AssertionError("FakeProvider has no responses left")
        return self._responses.pop(0)
```

In `my-agent/my_agent/providers/anthropic.py`, update signature and request call:

```python
    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_context: str = "",
        max_tokens: int = 8000,
        model: Optional[str] = None,
    ) -> ModelResponse:
```

```python
        response = self.client.messages.create(
            model=model or self.model,
            system=request_system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )
```

Return `stop_reason`:

```python
        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            final_text="\n".join(part for part in text_parts if part).strip(),
            stop_reason=getattr(response, "stop_reason", "") or "",
        )
```

- [ ] **Step 4: Run provider tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_anthropic_provider.py -q
```

Expected: PASS.

- [ ] **Step 5: Run existing loop smoke tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_fake_provider_records_system_context tests\test_agent_loop.py::test_agent_loop_executes_tool_and_returns_final_text -q
```

Expected: PASS, proving FakeProvider signature changes remain backward compatible.

- [ ] **Step 6: Commit provider boundary work**

Run:

```powershell
git add my-agent\my_agent\core\messages.py my-agent\my_agent\providers\base.py my-agent\my_agent\providers\fake.py my-agent\my_agent\providers\anthropic.py my-agent\tests\test_anthropic_provider.py
git commit -m "feat: expose provider recovery controls"
```

---

### Task 2: Recovery Module

**Files:**
- Create: `my-agent/tests/test_recovery.py`
- Create: `my-agent/my_agent/core/recovery.py`

- [ ] **Step 1: Write failing recovery tests**

Create `my-agent/tests/test_recovery.py`:

```python
import pytest

from my_agent.core.recovery import (
    RecoveryConfig,
    RecoveryState,
    is_overloaded_error,
    is_rate_limit_error,
    retry_delay,
    with_retry,
)


class RateLimitError(Exception):
    pass


class OverloadedError(Exception):
    pass


class RetryAfterError(Exception):
    retry_after = 2.5


def test_retry_delay_uses_retry_after_before_backoff():
    config = RecoveryConfig(random_uniform=lambda low, high: 999)

    assert retry_delay(3, RetryAfterError("429"), config) == 2.5


def test_retry_delay_uses_exponential_backoff_with_jitter():
    config = RecoveryConfig(random_uniform=lambda low, high: high)

    assert retry_delay(0, RuntimeError("429"), config) == 0.625
    assert retry_delay(1, RuntimeError("429"), config) == 1.25


def test_retry_delay_caps_base_delay():
    config = RecoveryConfig(random_uniform=lambda low, high: 0)

    assert retry_delay(10, RuntimeError("429"), config) == 32.0


def test_error_classification_matches_rate_limit_and_overload():
    assert is_rate_limit_error(RateLimitError("slow down")) is True
    assert is_rate_limit_error(RuntimeError("HTTP 429")) is True
    assert is_rate_limit_error(RuntimeError("rate limit exceeded")) is True
    assert is_overloaded_error(OverloadedError("busy")) is True
    assert is_overloaded_error(RuntimeError("HTTP 529")) is True
    assert is_overloaded_error(RuntimeError("server overloaded")) is True


def test_with_retry_retries_rate_limit_then_returns_result():
    sleeps = []
    config = RecoveryConfig(
        sleep=sleeps.append,
        random_uniform=lambda low, high: 0,
    )
    state = RecoveryState(current_model="primary")
    calls = []

    def flaky():
        calls.append("call")
        if len(calls) == 1:
            raise RateLimitError("429")
        return "ok"

    assert with_retry(flaky, state, config) == "ok"
    assert calls == ["call", "call"]
    assert sleeps == [0.5]


def test_with_retry_switches_to_fallback_after_three_overloads():
    sleeps = []
    config = RecoveryConfig(
        fallback_model="fallback",
        sleep=sleeps.append,
        random_uniform=lambda low, high: 0,
    )
    state = RecoveryState(current_model="primary")
    calls = []

    def flaky():
        calls.append(state.current_model)
        if len(calls) <= 3:
            raise OverloadedError("529 overloaded")
        return "ok"

    assert with_retry(flaky, state, config) == "ok"
    assert calls == ["primary", "primary", "primary", "fallback"]
    assert state.current_model == "fallback"
    assert sleeps == [0.5, 1.0, 2.0]


def test_with_retry_reraises_non_transient_errors():
    config = RecoveryConfig()
    state = RecoveryState(current_model="primary")

    with pytest.raises(ValueError, match="bad request"):
        with_retry(lambda: (_ for _ in ()).throw(ValueError("bad request")), state, config)


def test_with_retry_raises_after_retry_exhaustion():
    config = RecoveryConfig(
        max_retries=2,
        sleep=lambda delay: None,
        random_uniform=lambda low, high: 0,
    )
    state = RecoveryState(current_model="primary")

    with pytest.raises(RuntimeError, match="Max retries \\(2\\) exceeded"):
        with_retry(
            lambda: (_ for _ in ()).throw(RateLimitError("429")),
            state,
            config,
        )
```

- [ ] **Step 2: Run recovery tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_recovery.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.core.recovery'`.

- [ ] **Step 3: Add minimal recovery implementation**

Create `my-agent/my_agent/core/recovery.py`:

```python
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar


DEFAULT_MAX_TOKENS = 8000
ESCALATED_MAX_TOKENS = 64000
MAX_RECOVERY_RETRIES = 3
MAX_RETRIES = 10
BASE_DELAY_MS = 500
MAX_DELAY_MS = 32000
MAX_CONSECUTIVE_OVERLOADS = 3
CONTINUATION_PROMPT = (
    "Output token limit hit. Resume directly - no apology, no recap of what "
    "you were doing. Pick up mid-thought if that is where the cut happened. "
    "Break remaining work into smaller pieces."
)


T = TypeVar("T")


@dataclass
class RecoveryConfig:
    default_max_tokens: int = DEFAULT_MAX_TOKENS
    escalated_max_tokens: int = ESCALATED_MAX_TOKENS
    max_continuations: int = MAX_RECOVERY_RETRIES
    max_retries: int = MAX_RETRIES
    base_delay_ms: int = BASE_DELAY_MS
    max_delay_ms: int = MAX_DELAY_MS
    max_consecutive_overloads: int = MAX_CONSECUTIVE_OVERLOADS
    fallback_model: Optional[str] = None
    sleep: Callable[[float], None] = time.sleep
    random_uniform: Callable[[float, float], float] = random.uniform


@dataclass
class RecoveryState:
    current_model: Optional[str] = None
    has_escalated: bool = False
    continuation_count: int = 0
    consecutive_overloads: int = 0
    has_attempted_reactive_compact: bool = False


def retry_delay(attempt: int, exc: BaseException, config: RecoveryConfig) -> float:
    retry_after = getattr(exc, "retry_after", None)
    if retry_after is not None:
        return float(retry_after)
    base = min(config.base_delay_ms * (2 ** attempt), config.max_delay_ms) / 1000
    return base + config.random_uniform(0, base * 0.25)


def is_rate_limit_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "ratelimit" in name or "429" in message or "rate limit" in message


def is_overloaded_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "overload" in name or "529" in message or "overloaded" in message


def is_transient_error(exc: BaseException) -> bool:
    return is_rate_limit_error(exc) or is_overloaded_error(exc)


def with_retry(fn: Callable[[], T], state: RecoveryState, config: RecoveryConfig) -> T:
    for attempt in range(config.max_retries):
        try:
            result = fn()
            state.consecutive_overloads = 0
            return result
        except Exception as exc:
            if is_overloaded_error(exc):
                state.consecutive_overloads += 1
                if (
                    state.consecutive_overloads >= config.max_consecutive_overloads
                    and config.fallback_model
                ):
                    state.current_model = config.fallback_model
                    state.consecutive_overloads = 0
            elif not is_rate_limit_error(exc):
                raise
            config.sleep(retry_delay(attempt, exc, config))
    raise RuntimeError(f"Max retries ({config.max_retries}) exceeded")
```

- [ ] **Step 4: Run recovery tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_recovery.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit recovery module**

Run:

```powershell
git add my-agent\my_agent\core\recovery.py my-agent\tests\test_recovery.py
git commit -m "feat: add s11 recovery manager"
```

---

### Task 3: AgentLoop Recovery Integration

**Files:**
- Modify: `my-agent/tests/test_agent_loop.py`
- Modify: `my-agent/my_agent/core/loop.py`

- [ ] **Step 1: Add failing max-token recovery tests**

Append to `my-agent/tests/test_agent_loop.py`:

```python
from my_agent.core.recovery import CONTINUATION_PROMPT, RecoveryConfig
```

If the import section already has nearby imports, place it with the other `my_agent.core` imports.

Append these provider helpers and tests:

```python
class RecordingRequestProvider:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create_message(
        self,
        messages,
        tools,
        system_context="",
        max_tokens=8000,
        model=None,
    ):
        self.calls.append({
            "messages": [dict(message) for message in messages],
            "max_tokens": max_tokens,
            "model": model,
            "system_context": system_context,
        })
        if not self._responses:
            raise AssertionError("RecordingRequestProvider has no responses left")
        next_response = self._responses.pop(0)
        if isinstance(next_response, BaseException):
            raise next_response
        return next_response


def test_agent_loop_escalates_max_tokens_without_appending_truncated_output():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "partial"}],
            final_text="partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "done"
    assert [call["max_tokens"] for call in provider.calls] == [8000, 64000]
    assert provider.calls[1]["messages"] == [
        {"role": "user", "content": "write a long answer"}
    ]


def test_agent_loop_continues_after_escalated_max_tokens():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "first partial"}],
            final_text="first partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "second partial"}],
            final_text="second partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "done"
    assert provider.calls[2]["messages"][-2:] == [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "second partial"}],
        },
        {"role": "user", "content": CONTINUATION_PROMPT},
    ]


def test_agent_loop_stops_after_continuation_limit_for_max_tokens():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "first partial"}],
            final_text="first partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 1"}],
            final_text="partial 1",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 2"}],
            final_text="partial 2",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 3"}],
            final_text="partial 3",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 4"}],
            final_text="partial 4",
            stop_reason="max_tokens",
        ),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "partial 4"
    assert len(provider.calls) == 5
```

- [ ] **Step 2: Run max-token tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_escalates_max_tokens_without_appending_truncated_output tests\test_agent_loop.py::test_agent_loop_continues_after_escalated_max_tokens tests\test_agent_loop.py::test_agent_loop_stops_after_continuation_limit_for_max_tokens -q
```

Expected: FAIL because `AgentLoop` does not yet pass `max_tokens` or handle `stop_reason == "max_tokens"`.

- [ ] **Step 3: Add failing transient retry and fallback tests**

Append to `my-agent/tests/test_agent_loop.py`:

```python
def test_agent_loop_retries_transient_rate_limit_errors():
    sleeps = []
    provider = RecordingRequestProvider([
        RuntimeError("HTTP 429 rate limit"),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(
        provider=provider,
        tools=[],
        recovery=RecoveryConfig(
            sleep=sleeps.append,
            random_uniform=lambda low, high: 0,
        ),
    )

    result = loop.run("hello")

    assert result.final_text == "done"
    assert len(provider.calls) == 2
    assert sleeps == [0.5]


def test_agent_loop_switches_to_fallback_model_after_overloads():
    sleeps = []
    provider = RecordingRequestProvider([
        RuntimeError("HTTP 529 overloaded"),
        RuntimeError("HTTP 529 overloaded"),
        RuntimeError("HTTP 529 overloaded"),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(
        provider=provider,
        tools=[],
        recovery=RecoveryConfig(
            fallback_model="fallback-model",
            sleep=sleeps.append,
            random_uniform=lambda low, high: 0,
        ),
    )

    result = loop.run("hello")

    assert result.final_text == "done"
    assert [call["model"] for call in provider.calls] == [
        None,
        None,
        None,
        "fallback-model",
    ]
    assert sleeps == [0.5, 1.0, 2.0]
```

- [ ] **Step 4: Run transient tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_retries_transient_rate_limit_errors tests\test_agent_loop.py::test_agent_loop_switches_to_fallback_model_after_overloads -q
```

Expected: FAIL because `AgentLoop.__init__()` does not yet accept `recovery`.

- [ ] **Step 5: Wire recovery into AgentLoop**

In `my-agent/my_agent/core/loop.py`, add imports:

```python
from my_agent.core.recovery import (
    CONTINUATION_PROMPT,
    RecoveryConfig,
    RecoveryState,
    with_retry,
)
```

Extend `AgentLoop.__init__()`:

```python
        recovery: Optional[RecoveryConfig] = None,
```

Set the instance field:

```python
        self.recovery = recovery or RecoveryConfig()
```

At the start of `run()`, after memory setup and before `tool_defs`, create request-scoped state:

```python
        recovery_state = RecoveryState()
        max_tokens = self.recovery.default_max_tokens
```

Replace the provider call block with this shape:

```python
            try:
                response = with_retry(
                    lambda: self.provider.create_message(
                        request_messages,
                        tool_defs,
                        system_context=system_context,
                        max_tokens=max_tokens,
                        model=recovery_state.current_model,
                    ),
                    recovery_state,
                    self.recovery,
                )
            except Exception as exc:
                if (
                    self.compaction is not None
                    and self.compaction.is_prompt_too_long(exc)
                    and not recovery_state.has_attempted_reactive_compact
                    and self.compaction.can_reactive_retry()
                ):
                    self.compaction.record_reactive_retry()
                    recovery_state.has_attempted_reactive_compact = True
                    messages[:] = self.compaction.reactive_compact(messages)
                    continue
                raise
            if self.compaction is not None:
                self.compaction.reset_reactive_retries()
```

Immediately after `model_turns += 1` and before appending assistant output, add:

```python
            if response.stop_reason == "max_tokens":
                if not recovery_state.has_escalated:
                    max_tokens = self.recovery.escalated_max_tokens
                    recovery_state.has_escalated = True
                    continue
                messages.append({"role": "assistant", "content": response.content})
                if recovery_state.continuation_count < self.recovery.max_continuations:
                    messages.append({"role": "user", "content": CONTINUATION_PROMPT})
                    recovery_state.continuation_count += 1
                    continue
                return response
```

Keep the existing assistant append and tool execution logic after this block:

```python
            messages.append({"role": "assistant", "content": response.content})
```

- [ ] **Step 6: Run S11 loop tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_escalates_max_tokens_without_appending_truncated_output tests\test_agent_loop.py::test_agent_loop_continues_after_escalated_max_tokens tests\test_agent_loop.py::test_agent_loop_stops_after_continuation_limit_for_max_tokens tests\test_agent_loop.py::test_agent_loop_retries_transient_rate_limit_errors tests\test_agent_loop.py::test_agent_loop_switches_to_fallback_model_after_overloads -q
```

Expected: PASS.

- [ ] **Step 7: Run existing compaction/system prompt loop tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py::test_agent_loop_reactive_compacts_and_retries_prompt_too_long tests\test_agent_loop.py::test_agent_loop_reraises_prompt_too_long_after_reactive_retry_limit tests\test_agent_loop.py::test_agent_loop_refreshes_system_prompt_after_tool_round -q
```

Expected: PASS.

- [ ] **Step 8: Run full loop tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_agent_loop.py -q
```

Expected: PASS.

- [ ] **Step 9: Commit loop integration**

Run:

```powershell
git add my-agent\my_agent\core\loop.py my-agent\tests\test_agent_loop.py
git commit -m "feat: recover agent loop provider failures"
```

---

### Task 4: CLI And Documentation Wiring

**Files:**
- Modify: `my-agent/tests/test_cli_s07.py`
- Modify: `my-agent/my_agent/cli.py`
- Modify: `README.md`
- Modify: `my-agent/README.md`

- [ ] **Step 1: Add failing CLI assertions**

In `my-agent/tests/test_cli_s07.py`, add this test near the other `build_loop` tests:

```python
def test_build_loop_configures_s11_recovery_fallback_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setenv("FALLBACK_MODEL_ID", "fallback-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    assert loop.recovery.fallback_model == "fallback-model"
```

Update `test_main_prints_s10_title()` to `test_main_prints_s11_title()`:

```python
def test_main_prints_s11_title(monkeypatch, capsys):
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
    assert "my-agent s11: Error Recovery" in output
    assert prompts == ["s11 >> "]
```

- [ ] **Step 2: Run CLI tests to verify they fail**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_cli_s07.py -q
```

Expected: FAIL because `loop.recovery` is not wired from CLI and the title still says S10.

- [ ] **Step 3: Wire recovery config and S11 labels in CLI**

In `my-agent/my_agent/cli.py`, add import:

```python
from my_agent.core.recovery import RecoveryConfig
```

Before returning `AgentLoop`, create:

```python
    recovery = RecoveryConfig(fallback_model=os.getenv("FALLBACK_MODEL_ID"))
```

Pass it to `AgentLoop`:

```python
        recovery=recovery,
```

Update the CLI title and prompt:

```python
    print("my-agent s11: Error Recovery")
```

```python
            user_text = input("s11 >> ").strip()
```

Update the main docstring prompt reference from `s10 >>` to `s11 >>`.

- [ ] **Step 4: Update README files**

In root `README.md`, change:

```markdown
The runnable project lives in [`my-agent/`](my-agent/). Its implementation currently covers S01-S10.
```

to:

```markdown
The runnable project lives in [`my-agent/`](my-agent/). Its implementation currently covers S01-S11.
```

Add this bullet after S10:

```markdown
- S11: error recovery for max-token truncation, prompt-too-long reactive compaction, 429/529 retry, and optional fallback model switching.
```

Add `FALLBACK_MODEL_ID` to the env example:

```env
FALLBACK_MODEL_ID=deepseek-v4
```

Update the CLI startup block:

```text
my-agent s11: Error Recovery
s11 >>
```

In `my-agent/README.md`, add a S09 section if it is missing:

```markdown
当前 s09 已实现：

- `MemoryManager` 选择、读取、抽取和合并持久记忆
- `.memory/MEMORY.md` 作为记忆索引
- 请求级 full-content memory injection
- 回合结束后进行 durable memory extraction
```

Add a S10 section if it is missing:

```markdown
当前 s10 已实现：

- `SystemPromptManager` 按真实运行状态组装系统提示词
- prompt context 包含工作目录、工具列表、skill catalog 和 memory index
- prompt 字符串使用确定性 JSON cache key 缓存
- `AgentLoop` 在每次 provider 请求前刷新系统提示词
```

Add the S11 section:

```markdown
当前 s11 已实现：

- `max_tokens` 截断时先从 8000 升级到 64000 重试
- 升级后仍截断时追加 continuation prompt，最多 3 次
- `prompt_too_long` 继续复用 S08 reactive compact 后重试
- 429 / 529 临时错误使用指数退避和抖动重试
- 连续 3 次 529 且配置 `FALLBACK_MODEL_ID` 时切换备用模型
```

Add `FALLBACK_MODEL_ID` to the env example:

```env
FALLBACK_MODEL_ID=deepseek-v4
```

Update the CLI example text from S10 to S11 where present.

- [ ] **Step 5: Run CLI tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_cli_s07.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit CLI/docs wiring**

Run:

```powershell
git add my-agent\my_agent\cli.py my-agent\tests\test_cli_s07.py README.md my-agent\README.md
git commit -m "feat: wire s11 recovery into cli"
```

---

### Task 5: Full Verification And Review

**Files:**
- Verify all changed files.

- [ ] **Step 1: Run focused S11 tests**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest tests\test_recovery.py tests\test_anthropic_provider.py tests\test_agent_loop.py tests\test_cli_s07.py -q
```

Expected: PASS.

- [ ] **Step 2: Run full test suite**

Run:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
```

Working directory: `my-agent`

Expected: PASS for the full suite.

- [ ] **Step 3: Run whitespace check**

Run:

```powershell
git diff --check
```

Working directory: repository root.

Expected: no output and exit code 0.

- [ ] **Step 4: Inspect status and recent commits**

Run:

```powershell
git status --short --branch
git log --oneline -8
```

Expected:

- Only the four pre-existing untracked files remain unstaged.
- S11 design, plan, and implementation commits are at the top of `main`.

- [ ] **Step 5: Review behavior against the spec**

Confirm:

- `ModelResponse.stop_reason` is optional and backward compatible.
- Provider calls accept request-scoped `max_tokens` and `model`.
- `AnthropicProvider` forwards `max_tokens` and maps `stop_reason`.
- `RecoveryConfig` and `RecoveryState` own S11 retry state.
- `with_retry()` handles 429 and 529 only, with no real sleeps in tests.
- 529 fallback switches to `FALLBACK_MODEL_ID` after three overloads.
- `AgentLoop` checks `max_tokens` before appending assistant output.
- First max-token recovery retries the same request at 64000 tokens without appending truncated content.
- Later max-token recovery appends truncated content plus `CONTINUATION_PROMPT` up to three times.
- `prompt_too_long` still uses S08 reactive compaction and only retries once.
- S09 memory injection remains request-copy-only.
- S10 system prompt refresh still happens before every provider request.
- CLI title/prompt show S11.
- README files mention S11 and `FALLBACK_MODEL_ID`.

- [ ] **Step 6: Commit final review fixes if needed**

If review changes are made, run:

```powershell
git add my-agent\my_agent my-agent\tests README.md my-agent\README.md
git commit -m "fix: polish s11 recovery behavior"
```

Expected: this commit exists only if Step 5 required edits.

---

## Self Review

- Spec coverage: Task 1 covers provider boundary and `stop_reason`; Task 2 covers recovery state, delay, classification, retry, and fallback; Task 3 covers loop integration for max tokens, transient errors, fallback, prompt-too-long, and S10 refresh preservation; Task 4 covers CLI and docs; Task 5 covers full verification.
- Scope check: The plan implements the teaching S11 paths only. It does not add streaming recovery, full Claude Code reason transitions, token-budget diminishing returns, background tasks, or S12 task graph behavior.
- Type consistency: `RecoveryConfig`, `RecoveryState`, `CONTINUATION_PROMPT`, `with_retry()`, `ModelResponse.stop_reason`, and `AgentLoop(..., recovery=...)` are introduced before later tasks use them.
