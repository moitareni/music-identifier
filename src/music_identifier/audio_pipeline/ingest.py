"""Ingestão estritamente cega (Blind Mode) e conversão de áudio via FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
import uuid
import wave
from pathlib import Path

from music_identifier.domain.models import AudioInput
from music_identifier.domain.policies import LanguageCode


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("FFmpeg não encontrado no PATH do sistema.")
    return path


def read_wav_duration(wav_path: Path | str) -> float:
    """Lê a duração exata (s) de um arquivo WAV PCM."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    if rate <= 0:
        return 0.0
    return frames / float(rate)


def to_mono_16k(input_wav: Path | str, output_wav: Path | str) -> Path:
    """Converte um WAV para 16kHz mono PCM-16 linear via FFmpeg."""
    ffmpeg = _require_ffmpeg()
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(input_wav),
            "-map_metadata",
            "-1",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
    return dst


class BlindAudioIngestor:
    """Extrai faixa de áudio removendo nome original e todos os metadados (Blind Mode)."""

    def __init__(self, target_sample_rate: int = 44100, channels: int = 2) -> None:
        self._sample_rate = target_sample_rate
        self._channels = channels

    def ingest(
        self,
        source_path: Path | str,
        work_dir: Path | str,
        language_hint: LanguageCode = LanguageCode.AUTO,
        opaque_id: str | None = None,
    ) -> AudioInput:
        ffmpeg = _require_ffmpeg()
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Arquivo de áudio/vídeo não encontrado: {src}")

        out_id = opaque_id or uuid.uuid4().hex[:12]
        out_dir = Path(work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{out_id}.wav"

        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-vn",
                "-ar",
                str(self._sample_rate),
                "-ac",
                str(self._channels),
                "-c:a",
                "pcm_s16le",
                str(dst),
            ],
            check=True,
        )

        duration = read_wav_duration(dst)
        return AudioInput(
            opaque_id=out_id,
            audio_path=str(dst),
            duration_seconds=duration if duration > 0.0 else None,
            language_hint=language_hint,
        )
