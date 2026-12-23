"""Separador vocal de escalonamento condicional (Nível 2): BS-RoFormer + Ensemble."""

from __future__ import annotations

from music_identifier.domain.models import AudioInput, Stem
from music_identifier.domain.ports import ComputeWorker


class BSRoFormerEnsembleSeparator:
    """Combina BS-RoFormer com Mel-Band RoFormer (50/50) quando Nível 1 tem baixa confiança."""

    name: str = "bs_roformer_ensemble"
    DEFAULT_PRIMARY = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    DEFAULT_ENSEMBLE = "vocals_mel_band_roformer.ckpt"

    def __init__(
        self,
        worker: ComputeWorker,
        primary_model: str = DEFAULT_PRIMARY,
        ensemble_model: str | None = DEFAULT_ENSEMBLE,
    ) -> None:
        self._worker = worker
        self._primary_model = primary_model
        self._ensemble_model = ensemble_model

    def separate(self, audio: AudioInput, output_dir: str) -> list[Stem]:
        payload: dict[str, object] = {
            "audio_path": audio.audio_path,
            "output_dir": output_dir,
            "model_name": self._primary_model,
        }
        if self._ensemble_model:
            payload["ensemble_model"] = self._ensemble_model
        result = self._worker.run_task("separate_vocals", payload)
        raw_stems = result.get("stems", [])
        if not isinstance(raw_stems, list):
            return []
        return [Stem.model_validate(item) for item in raw_stems]
