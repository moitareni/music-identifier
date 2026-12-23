"""Telemetria leve para medição de runtime e detalhes por estágio."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from music_identifier.domain.models import StageTiming

logger = logging.getLogger("music_identifier")


class PipelineTelemetry:
    """Acumula tempos e metadados técnicos dos estágios de uma execução."""

    def __init__(self, opaque_id: str) -> None:
        self.opaque_id = opaque_id
        self._timings: list[StageTiming] = []

    @contextmanager
    def track(
        self,
        stage: str,
        **details: str | int | float | bool,
    ) -> Iterator[dict[str, str | int | float | bool]]:
        """Mede o tempo gasto num estágio e registra detalhes opcionais."""
        mutable_details: dict[str, str | int | float | bool] = dict(details)
        t0 = time.perf_counter()
        try:
            yield mutable_details
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            timing = StageTiming(stage=stage, elapsed_seconds=elapsed, details=mutable_details)
            self._timings.append(timing)
            logger.info(
                "stage=%s opaque_id=%s elapsed=%.3fs details=%s",
                stage,
                self.opaque_id,
                elapsed,
                mutable_details,
            )

    @property
    def timings(self) -> tuple[StageTiming, ...]:
        """Retorna os registros em ordem cronológica."""
        return tuple(self._timings)

    @property
    def total_elapsed_seconds(self) -> float:
        """Soma dos tempos registrados em todos os estágios."""
        return sum(item.elapsed_seconds for item in self._timings)

    def to_summary_dict(self) -> dict[str, Any]:
        """Resumo serializável para logs, JSON ou relatórios de benchmark."""
        return {
            "opaque_id": self.opaque_id,
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 4),
            "stages": [item.model_dump() for item in self._timings],
        }
