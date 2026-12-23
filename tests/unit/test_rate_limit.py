"""Testes unitários para TokenBucketRateLimiter e CircuitBreaker."""

from __future__ import annotations

import pytest

from music_identifier.infra.rate_limit import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    TokenBucketRateLimiter,
)


def test_rate_limiter_waits_and_adds_jitter() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleeper(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = TokenBucketRateLimiter(
        rate_per_second=2.0,
        burst=1,
        jitter_range=(0.1, 0.1),
        clock=clock,
        sleeper=sleeper,
        rng=lambda a, b: a,
    )
    first_sleep = limiter.acquire()
    assert first_sleep == pytest.approx(0.1)
    second_sleep = limiter.acquire()
    assert second_sleep == pytest.approx(0.6)  # 0.5 token wait + 0.1 jitter
    assert len(sleeps) == 3


def test_circuit_breaker_lifecycle() -> None:
    now = [0.0]
    cb = CircuitBreaker(
        name="searxng",
        failure_threshold=2,
        recovery_timeout_seconds=30.0,
        clock=lambda: now[0],
    )
    assert cb.state == CircuitState.CLOSED
    cb.before_call()
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    with pytest.raises(CircuitOpenError) as exc_info:
        cb.before_call()
    assert exc_info.value.provider == "searxng"
    assert exc_info.value.retry_after == pytest.approx(30.0)

    now[0] = 30.0
    assert cb.state == CircuitState.HALF_OPEN
    cb.before_call()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    now[0] = 60.0
    assert cb.state == CircuitState.HALF_OPEN
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.retry_after == 0.0
