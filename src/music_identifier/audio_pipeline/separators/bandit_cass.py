"""Separação Fala vs. Música (CASS / BandIt) e seleção de janelas para fingerprinting."""

from __future__ import annotations

import wave
from pathlib import Path

from music_identifier.audio_pipeline.triage import compute_frame_rms_db
from music_identifier.domain.models import AudioInput, Stem
from music_identifier.domain.ports import ComputeWorker


def slice_wav_window(
    input_wav: Path | str,
    output_wav: Path | str,
    start_s: float,
    end_s: float,
) -> Path:
    """Recorta um intervalo (start_s, end_s) de um WAV PCM usando apenas stdlib."""
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(input_wav), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        width = src.getsampwidth()
        total = src.getnframes()
        start_frame = max(0, min(total, int(start_s * rate)))
        end_frame = max(start_frame, min(total, int(end_s * rate)))
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)

    with wave.open(str(dst), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(frames)
    return dst


def select_fingerprint_windows(
    wav_path: Path | str,
    window_seconds: float = 10.0,
    max_windows: int = 3,
    min_gap_seconds: float = 8.0,
    frame_ms: int = 100,
) -> list[tuple[float, float]]:
    """Seleciona até max_windows trechos com maior energia musical e menor variância abrupta."""
    db_values, duration = compute_frame_rms_db(wav_path, frame_ms=frame_ms)
    if duration <= 0.0:
        return []
    if duration <= window_seconds or not db_values:
        return [(0.0, round(duration, 3))]

    frame_sec = frame_ms / 1000.0
    win_frames = max(1, round(window_seconds / frame_sec))
    hop_frames = max(1, win_frames // 4)
    n = len(db_values)

    if n <= win_frames:
        return [(0.0, round(duration, 3))]

    scored: list[tuple[float, float, float]] = []
    for start_idx in range(0, n - win_frames + 1, hop_frames):
        chunk = db_values[start_idx : start_idx + win_frames]
        mean_db = sum(chunk) / len(chunk)
        if mean_db <= -75.0:
            continue
        var = sum((x - mean_db) ** 2 for x in chunk) / len(chunk)
        std_db = var**0.5
        # Favorece energia constante (música sustentada) e penaliza rajadas/silêncio
        score = mean_db - 0.35 * std_db
        s_t = start_idx * frame_sec
        e_t = min(duration, s_t + window_seconds)
        scored.append((score, round(s_t, 3), round(e_t, 3)))

    if not scored:
        return [(0.0, round(min(duration, window_seconds), 3))]

    scored.sort(key=lambda item: -item[0])
    chosen: list[tuple[float, float]] = []
    for _score, s_t, e_t in scored:
        if len(chosen) >= max_windows:
            break
        if any(abs(s_t - cs) < min_gap_seconds for cs, _ in chosen):
            continue
        chosen.append((s_t, e_t))

    chosen.sort(key=lambda pair: pair[0])
    return chosen


class BandItCASSSeparator:
    """Separador Fala / Música / SFX (CASS) via ComputeWorker para o Fast Path."""

    name: str = "bandit_cass"
    DEFAULT_MODEL = "bandit_plus_dnr.ckpt"

    def __init__(self, worker: ComputeWorker, model_name: str = DEFAULT_MODEL) -> None:
        self._worker = worker
        self._model_name = model_name

    def separate(self, audio: AudioInput, output_dir: str) -> list[Stem]:
        result = self._worker.run_task(
            "separate_cass",
            {
                "audio_path": audio.audio_path,
                "output_dir": output_dir,
                "model_name": self._model_name,
            },
        )
        raw_stems = result.get("stems", [])
        if not isinstance(raw_stems, list):
            return []
        stems = [Stem.model_validate(item) for item in raw_stems]
        stems.sort(key=lambda s: 0 if s.kind == "music" else 1)
        return stems
