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
        with_retry(
            lambda: (_ for _ in ()).throw(ValueError("bad request")),
            state,
            config,
        )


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
