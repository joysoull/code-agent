# S11 Error Recovery Design

## Context

S11 follows the updated tutorial in `learn-claude-code/s11_error_recovery`.
The current project already has:

- S08 `CompactionManager` with proactive compaction and one-shot reactive compact for `prompt_too_long`.
- S09 memory loading, request-time full-content memory injection, and durable memory extraction.
- S10 `SystemPromptManager`, which refreshes the system prompt from real runtime state before every provider request.

S11 should not replace those systems. It adds a small recovery layer around provider calls so the agent can recover from common LLM/API failure modes instead of crashing or returning prematurely.

## Goals

- Recover from output truncation when a response stops because of `max_tokens`.
- Recover from context-limit errors by using the existing reactive compaction path.
- Retry transient API errors such as 429 rate limits and 529 overloads with exponential backoff and jitter.
- Switch to `FALLBACK_MODEL_ID` after repeated 529 overloads when a fallback model is configured.
- Preserve S08 compaction, S09 memory injection, and S10 runtime prompt assembly semantics.
- Keep the implementation testable without real network calls.

## Non-Goals

- Do not implement Claude Code's full reason/transition matrix.
- Do not implement streaming error quarantine.
- Do not implement token-budget continuation or diminishing-returns detection.
- Do not add background recovery, task-system persistence, or S12 task graph behavior.
- Do not change tool definitions or add new tools.

## Current Gaps

`AnthropicProvider.create_message()` currently hardcodes `max_tokens=8000`, so the loop cannot escalate output budget.

`ModelResponse` currently does not expose `stop_reason`, so the loop cannot distinguish normal completion from `max_tokens` truncation.

`AgentLoop` currently has ad hoc handling for `prompt_too_long`, but no shared state for max-token escalation, continuation prompts, transient retries, or fallback model switching.

## Design

### Provider Boundary

Extend `ChatProvider.create_message()` with two optional request controls:

- `max_tokens: int = 8000`
- `model: Optional[str] = None`

The default behavior remains unchanged for existing callers. When `model` is provided, providers use it for that request only. This allows S11 to switch to `FALLBACK_MODEL_ID` without rebuilding provider objects or mutating permanent provider configuration.

`AnthropicProvider` will pass `max_tokens` to `client.messages.create()` and choose `model or self.model` as the request model.

### Response Shape

Extend `ModelResponse` with:

- `stop_reason: str = ""`

`AnthropicProvider` will copy `response.stop_reason` into this field. Tests can construct `ModelResponse(stop_reason="max_tokens", ...)` directly.

Existing tests and callers remain valid because the field has a default.

### Recovery Module

Create `my_agent.core.recovery` with:

- `RecoveryState`
- `RecoveryConfig`
- `retry_delay()`
- `is_rate_limit_error()`
- `is_overloaded_error()`
- `is_transient_error()`
- `with_retry()`
- `CONTINUATION_PROMPT`

`RecoveryState` tracks per-run recovery state:

- `has_escalated`
- `continuation_count`
- `consecutive_overloads`
- `has_attempted_reactive_compact`
- `current_model`

`RecoveryConfig` contains tutorial constants:

- `default_max_tokens = 8000`
- `escalated_max_tokens = 64000`
- `max_continuations = 3`
- `max_retries = 10`
- `base_delay_ms = 500`
- `max_delay_ms = 32000`
- `max_consecutive_overloads = 3`
- `fallback_model = None`

`retry_delay()` implements the tutorial backoff:

`min(base_delay_ms * 2**attempt, max_delay_ms) / 1000 + random(0, base * 0.25)`

If an error exposes a `retry_after` attribute, that value takes precedence.

`with_retry()` wraps the provider call and handles only transient errors:

- 429/rate-limit errors sleep and retry.
- 529/overloaded errors sleep and retry.
- After three consecutive overloads, switch `state.current_model` to `fallback_model` if configured, then continue retrying.
- Non-transient errors are re-raised for `AgentLoop` to handle.
- After `max_retries`, raise `RuntimeError("Max retries (10) exceeded")`.

To keep tests fast, `RecoveryConfig` accepts injectable `sleep` and `random_uniform` callables. Production uses `time.sleep` and `random.uniform`.

### Agent Loop Integration

`AgentLoop.run()` creates one `RecoveryState` per user request. State does not leak between separate CLI prompts.

Before each provider call, the loop still:

1. Applies todo reminders.
2. Applies S08 proactive compaction.
3. Injects S09 loaded memories into the request copy.
4. Refreshes S10 system prompt context.

Then it calls the provider through `with_retry()`, passing:

- current request messages
- current tools
- current system context
- `max_tokens`
- `state.current_model`

The existing `prompt_too_long` handling becomes part of the same recovery state:

- If the provider call raises a prompt-too-long error and reactive compact has not been attempted, call `compaction.record_reactive_retry()`, replace `messages[:]` with `compaction.reactive_compact(messages)`, set `state.has_attempted_reactive_compact = True`, and continue.
- If reactive compact was already attempted or `compaction.can_reactive_retry()` is false, re-raise the exception.

### Max Tokens Path

The loop checks `response.stop_reason` before appending assistant output to `messages`.

When `response.stop_reason == "max_tokens"`:

1. If `state.has_escalated` is false:
   - Set `max_tokens = config.escalated_max_tokens`.
   - Set `state.has_escalated = True`.
   - Continue without appending the truncated response.
2. If already escalated:
   - Append the truncated assistant response to `messages`.
   - If `state.continuation_count < config.max_continuations`, append the tutorial continuation prompt as a user message, increment `continuation_count`, and continue.
   - Otherwise return the truncated response as the best available result.

The continuation prompt is:

```text
Output token limit hit. Resume directly - no apology, no recap of what you were doing. Pick up mid-thought if that is where the cut happened. Break remaining work into smaller pieces.
```

The text uses an ASCII hyphen in this project to stay consistent with the repository's editing rules.

### Transient Error Classification

The teaching implementation classifies errors by exception class name and message text:

- Rate limit: class name contains `RateLimit`, message contains `429`, or message contains `rate limit`.
- Overload: class name contains `Overload`, message contains `529`, or message contains `overloaded`.

This keeps the provider abstraction independent of Anthropic SDK exception classes while still matching real API failure modes.

### CLI Wiring

`cli.build_loop()` reads:

- `MODEL_ID`
- `FALLBACK_MODEL_ID`

It passes `RecoveryConfig(fallback_model=os.getenv("FALLBACK_MODEL_ID"))` to `AgentLoop`.

The CLI title changes from S10 to:

```text
my-agent s11: Error Recovery
```

The prompt changes to:

```text
s11 >>
```

### Documentation Updates

Update:

- root `README.md`
- `my-agent/README.md`

Both should mention S11 error recovery and the optional `FALLBACK_MODEL_ID` environment variable.

## Data Flow

```text
messages
  -> proactive compaction
  -> S09 memory request injection
  -> S10 system prompt refresh
  -> S11 with_retry(provider.create_message)
       -> transient retry / fallback model
       -> prompt_too_long reactive compact
       -> max_tokens escalation or continuation
  -> normal tool execution or final response
```

## Error Handling

Transient 429/529 errors are retried by `with_retry()`. Non-transient errors remain visible to existing loop logic.

Prompt-too-long errors continue to rely on `CompactionManager.is_prompt_too_long()`, `can_reactive_retry()`, `record_reactive_retry()`, and `reactive_compact()`.

Max-token truncation is not treated as an exception. It is a response-state recovery path that runs before appending assistant output.

## Testing Strategy

Unit tests for `my_agent.core.recovery`:

- `retry_delay()` uses exponential backoff, cap, jitter, and `retry_after`.
- 429 errors retry and then return the provider result.
- 529 errors switch to fallback model after three consecutive overloads.
- Non-transient errors are re-raised immediately.
- Retry exhaustion raises a clear runtime error.

Loop integration tests:

- `max_tokens` first escalates to 64000 without appending truncated output.
- Repeated `max_tokens` appends truncated output and continuation prompts up to the limit.
- `prompt_too_long` still triggers existing reactive compaction and retries once.
- 429/529 provider errors are retried without executing tools twice.
- Fallback model is passed to the provider after repeated overloads.
- S10 system prompt refresh still happens before every provider request.

Provider tests:

- `AnthropicProvider` forwards `max_tokens`.
- `AnthropicProvider` can override the request model for one call.
- `AnthropicProvider` maps SDK `stop_reason` into `ModelResponse.stop_reason`.

CLI tests:

- `build_loop()` configures `RecoveryConfig` with `FALLBACK_MODEL_ID`.
- CLI title and prompt show S11.

Full suite verification remains:

```powershell
cd my-agent
.\.venv\Scripts\python -m pytest
```

## Acceptance Criteria

- S11 tutorial behavior is implemented for `max_tokens`, `prompt_too_long`, and 429/529 transient failures.
- Existing S08/S09/S10 behavior remains covered by tests and unchanged in public behavior.
- No real sleeps occur in tests.
- Provider protocol remains backward compatible through default parameters.
- All `my-agent` tests pass.
- Root and subproject README files mention S11.
