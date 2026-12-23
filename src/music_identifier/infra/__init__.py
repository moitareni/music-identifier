"""Infraestrutura transversal: cache, rate limiting, circuit breaker, telemetria e config."""

from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.config import (
    AppConfig,
    ComputeConfig,
    ProviderConfig,
    SearchConfig,
    load_config,
)
from music_identifier.infra.local_gpu import LocalGPUWorker, LocalGPUWorkerError
from music_identifier.infra.rate_limit import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    TokenBucketRateLimiter,
)
from music_identifier.infra.remote_gpu import ColabWorker, ColabWorkerError
from music_identifier.infra.telemetry import PipelineTelemetry

__all__ = [
    "AppConfig",
    "CircuitBreaker",
    "CircuitOpenError",
    "CircuitState",
    "ColabWorker",
    "ColabWorkerError",
    "ComputeConfig",
    "LocalGPUWorker",
    "LocalGPUWorkerError",
    "PipelineTelemetry",
    "ProviderConfig",
    "SQLiteCache",
    "SearchConfig",
    "TokenBucketRateLimiter",
    "load_config",
]
