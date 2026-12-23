"""Separador vocal padrão (Nível 1): Mel-Band RoFormer stem puro."""

from __future__ import annotations

from music_identifier.domain.models import AudioInput, Stem
from music_identifier.domain.ports import ComputeWorker


class MelBandRoFormerSeparator:
    """Executa vocals_mel_band_roformer.ckpt via ComputeWorker sem pós-processamento."""

    name: str = "mel_band_roformer"
    DEFAULT_MODEL = "vocals_mel_band_roformer.ckpt"

    def __init__(self, worker: ComputeWorker, model_name: str = DEFAULT_MODEL) -> None:
        self._worker = worker
        self._model_name = model_name

    def separate(self, audio: AudioInput, output_dir: str) -> list[Stem]:
        result = self._worker.run_task(
            "separate_vocals",
            {
                "audio_path": audio.audio_path,
                "output_dir": output_dir,
                "model_name": self._model_name,
            },
        )
        raw_stems = result.get("stems", [])
        if not isinstance(raw_stems, list):
            return []
        return [Stem.model_validate(item) for item in raw_stems]
