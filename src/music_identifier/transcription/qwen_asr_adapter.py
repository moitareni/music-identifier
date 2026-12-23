"""Adapter Qwen3-ASR-1.7B em processo isolado via ComputeWorker."""

from __future__ import annotations

from collections.abc import Sequence

from music_identifier.domain.models import Stem, TranscriptSegment
from music_identifier.domain.policies import LanguageCode
from music_identifier.domain.ports import ComputeWorker


class QwenASRTranscriber:
    """Segunda hipótese ASR (especializada em voz cantada), sempre em processo isolado."""

    engine_name: str = "qwen3-asr-1.7b"

    def __init__(
        self,
        worker: ComputeWorker,
        model_id: str = "Qwen/Qwen3-ASR-1.7B",
    ) -> None:
        self._worker = worker
        self._model_id = model_id

    def transcribe(
        self,
        stem: Stem,
        language: LanguageCode = LanguageCode.AUTO,
        segments: Sequence[tuple[float, float]] | None = None,
    ) -> list[TranscriptSegment]:
        payload: dict[str, object] = {
            "audio_path": stem.path,
            "model_id": self._model_id,
            "language": language.value,
        }
        if segments:
            payload["segments"] = [[float(s), float(e)] for s, e in segments]

        result = self._worker.run_task("transcribe_qwen", payload)
        raw_segments = result.get("segments", [])
        if not isinstance(raw_segments, list):
            return []
        return [TranscriptSegment.model_validate(item) for item in raw_segments]
