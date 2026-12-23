"""Adapter faster-whisper (processo isolado via ComputeWorker) com word_timestamps."""

from __future__ import annotations

from music_identifier.domain.models import Stem, TranscriptSegment
from music_identifier.domain.policies import LanguageCode
from music_identifier.domain.ports import ComputeWorker


class WhisperTranscriber:
    """Executa Whisper large-v3 com word_timestamps=True em worker isolado."""

    engine_name: str = "whisper-large-v3"

    def __init__(
        self,
        worker: ComputeWorker,
        model_size: str = "large-v3",
        beam_size: int = 5,
    ) -> None:
        self._worker = worker
        self._model_size = model_size
        self._beam_size = beam_size
        self.engine_name = f"whisper-{model_size}"

    def transcribe(
        self,
        stem: Stem,
        language: LanguageCode = LanguageCode.AUTO,
    ) -> list[TranscriptSegment]:
        result = self._worker.run_task(
            "transcribe_whisper",
            {
                "audio_path": stem.path,
                "model_size": self._model_size,
                "beam_size": self._beam_size,
                "language": language.value,
                "word_timestamps": True,
                "condition_on_previous_text": False,
            },
        )
        raw_segments = result.get("segments", [])
        if not isinstance(raw_segments, list):
            return []
        return [TranscriptSegment.model_validate(item) for item in raw_segments]
