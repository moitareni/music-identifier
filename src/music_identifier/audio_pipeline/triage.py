"""Triagem acústica leve (duração, RMS, SNR estimado e roteamento de regime)."""

from __future__ import annotations

import itertools
import math
import struct
import wave
from pathlib import Path

from music_identifier.domain.models import AudioTriage
from music_identifier.domain.policies import AudioRegime


def compute_frame_rms_db(wav_path: Path | str, frame_ms: int = 50) -> tuple[list[float], float]:
    """Calcula lista de RMS em dBFS por frame e duração total (s) usando apenas stdlib."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        total_frames = wf.getnframes()
        raw = wf.readframes(total_frames)

    if sample_rate <= 0 or total_frames == 0:
        return [], 0.0
    if sample_width != 2:
        raise ValueError(f"Esperado WAV PCM-16 (2 bytes/amostra), recebido {sample_width}")

    duration = total_frames / float(sample_rate)
    samples = struct.unpack(f"<{total_frames * channels}h", raw)

    mono: list[float]
    if channels == 1:
        mono = [s / 32768.0 for s in samples]
    else:
        mono = [
            sum(samples[i : i + channels]) / (channels * 32768.0)
            for i in range(0, len(samples), channels)
        ]

    hop = max(1, int(sample_rate * frame_ms / 1000))
    db_values: list[float] = []
    for start in range(0, len(mono), hop):
        chunk = mono[start : start + hop]
        if not chunk:
            continue
        sq_mean = sum(x * x for x in chunk) / len(chunk)
        if sq_mean <= 1e-12:
            db_values.append(-120.0)
        else:
            db_values.append(10.0 * math.log10(sq_mean))

    return db_values, duration


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return -120.0
    idx = min(len(sorted_vals) - 1, max(0, round((len(sorted_vals) - 1) * pct)))
    return sorted_vals[idx]


class AudioTriager:
    """Estima regime acústico inicial sem exigir GPU ou libs externas."""

    def __init__(
        self,
        short_clip_threshold_seconds: float = 45.0,
        low_snr_threshold_db: float = 10.0,
        frame_ms: int = 50,
    ) -> None:
        self._short_threshold = short_clip_threshold_seconds
        self._low_snr_threshold = low_snr_threshold_db
        self._frame_ms = frame_ms

    def triage(self, wav_path: Path | str) -> AudioTriage:
        db_values, duration = compute_frame_rms_db(wav_path, frame_ms=self._frame_ms)
        if not db_values:
            return AudioTriage(
                duration_seconds=duration,
                estimated_snr_db=None,
                speech_over_music_ratio=None,
                recommended_regime=AudioRegime.UNKNOWN,
                should_run_cass=False,
            )

        ordered = sorted(db_values)
        p15 = _percentile(ordered, 0.15)
        p90 = _percentile(ordered, 0.90)
        snr_est = max(0.0, p90 - p15)

        # Heurística leve preparatória para a Fase 4 (CASS / BandIt):
        # fala humana sobreposta produz quedas/saltos frequentes > 8 dB entre frames adjacentes.
        if len(db_values) >= 2:
            jumps = sum(
                1 for a, b in itertools.pairwise(db_values) if abs(b - a) >= 8.0
            )
            variability_ratio = min(1.0, jumps / float(len(db_values) - 1))
        else:
            variability_ratio = 0.0

        if duration < self._short_threshold:
            regime = AudioRegime.SHORT_CLIP
        elif snr_est < self._low_snr_threshold:
            regime = AudioRegime.LOW_SNR_NOISY
        else:
            regime = AudioRegime.LONG_LIVE

        return AudioTriage(
            duration_seconds=round(duration, 3),
            estimated_snr_db=round(snr_est, 2),
            speech_over_music_ratio=round(variability_ratio, 3),
            recommended_regime=regime,
            should_run_cass=variability_ratio >= 0.35 and duration >= 8.0,
        )
