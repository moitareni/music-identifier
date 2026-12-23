"""Rate limiting (token bucket com jitter) e Circuit Breaker por provider."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from enum import StrEnum


class CircuitState(StrEnum):
    """Estados do Circuit Breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Levantada quando uma chamada é bloqueada por um Circuit Breaker aberto."""

    def __init__(self, provider: str, retry_after: float) -> None:
        self.provider = provider
        self.retry_after = max(0.0, retry_after)
        super().__init__(
            f"Circuit breaker aberto para '{provider}' "
            f"(tentar novamente em {self.retry_after:.1f}s)"
        )


class TokenBucketRateLimiter:
    """Limitador de taxa token-bucket com jitter opcional entre chamadas."""

    def __init__(
        self,
        rate_per_second: float,
        burst: int = 1,
        jitter_range: tuple[float, float] = (0.0, 0.0),
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        rng: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second deve ser maior que zero")
        if burst < 1:
            raise ValueError("burst deve ser >= 1")
        if jitter_range[0] < 0 or jitter_range[1] < jitter_range[0]:
            raise ValueError("jitter_range inválido")

        self._rate = rate_per_second
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._jitter_min, self._jitter_max = jitter_range
        self._clock = clock
        self._sleeper = sleeper
        self._rng = rng
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now

    def acquire(self, tokens: float = 1.0) -> float:
        """Aguarda até haver tokens disponíveis e retorna o tempo total dormido."""
        if tokens <= 0:
            raise ValueError("tokens deve ser maior que zero")
        slept = 0.0
        self._refill()
        if self._tokens < tokens:
            wait = (tokens - self._tokens) / self._rate
            self._sleeper(wait)
            slept += wait
            self._tokens = 0.0
            self._last_refill = self._clock()
        else:
            self._tokens -= tokens

        if self._jitter_max > 0.0:
            jitter = self._rng(self._jitter_min, self._jitter_max)
            if jitter > 0.0:
                self._sleeper(jitter)
                slept += jitter
                self._last_refill = self._clock()
        return slept


class CircuitBreaker:
    """Protege providers externos contra rajadas após falhas/CAPTCHA/429."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold deve ser >= 1")
        if recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds deve ser > 0")
        self.name = name
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout_seconds
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        """Estado atual (transita de OPEN para HALF_OPEN ao expirar o timeout)."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self._recovery_timeout
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    @property
    def retry_after(self) -> float:
        """Tempo restante (s) até permitir uma sonda HALF_OPEN."""
        if self.state != CircuitState.OPEN or self._opened_at is None:
            return 0.0
        remaining = self._recovery_timeout - (self._clock() - self._opened_at)
        return max(0.0, remaining)

    def allow_request(self) -> bool:
        """Indica se uma nova chamada pode prosseguir."""
        return self.state != CircuitState.OPEN

    def before_call(self) -> None:
        """Bloqueia a chamada com CircuitOpenError se o circuito estiver aberto."""
        if not self.allow_request():
            raise CircuitOpenError(self.name, self.retry_after)

    def record_success(self) -> None:
        """Reseta falhas e fecha o circuito."""
        self._failures = 0
        self._opened_at = None
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Registra falha; abre o circuito ao atingir o limite ou em sonda HALF_OPEN."""
        if self.state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            return
        self._failures += 1
        if self._failures >= self._failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()

    def reset(self) -> None:
        """Retorna manualmente o circuito ao estado CLOSED."""
        self.record_success()
