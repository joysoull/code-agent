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
