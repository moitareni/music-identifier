"""Testes da pipeline de áudio (ingestão blind com FFmpeg real, triagem e segmentação RMS)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from music_identifier.audio_pipeline.ingest import (
    BlindAudioIngestor,
    read_wav_duration,
    to_mono_16k,
)
from music_identifier.audio_pipeline.segmentation import SingingAwareSegmenter
from music_identifier.audio_pipeline.triage import AudioTriager
from music_identifier.domain.policies import AudioRegime, LanguageCode


def _write_tone_wav(
    path: Path,
    blocks: list[tuple[float, float]],
    sample_rate: int = 16000,
) -> None:
    """Gera WAV PCM-16 mono a partir de blocos (duracao_s, amplitude 0..1)."""
    samples: list[int] = []
    phase = 0.0
    freq = 440.0
    for duration, amp in blocks:
        count = int(sample_rate * duration)
        for _ in range(count):
            val = int(max(-1.0, min(1.0, amp * math.sin(phase))) * 32767)
            samples.append(val)
            phase += 2.0 * math.pi * freq / sample_rate
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_blind_ingest_and_to_mono_16k(tmp_path: Path) -> None:
    raw_file = tmp_path / "Bullet Bane - Sentir ao vivo (OFICIAL).wav"
    _write_tone_wav(raw_file, [(2.0, 0.5)], sample_rate=16000)

    ingestor = BlindAudioIngestor(target_sample_rate=44100, channels=2)
    audio_input = ingestor.ingest(
        raw_file,
        work_dir=tmp_path / "blind_work",
        language_hint=LanguageCode.PT,
    )
    assert "bullet" not in audio_input.opaque_id.lower()
    assert "bullet" not in Path(audio_input.audio_path).name.lower()
    assert audio_input.duration_seconds is not None
    assert abs(audio_input.duration_seconds - 2.0) < 0.05

    mono_16k = to_mono_16k(audio_input.audio_path, tmp_path / "stem_16k.wav")
    assert mono_16k.exists()
    assert abs(read_wav_duration(mono_16k) - 2.0) < 0.05


def test_audio_triager_classifies_regimes(tmp_path: Path) -> None:
    short_wav = tmp_path / "short.wav"
    _write_tone_wav(short_wav, [(5.0, 0.6), (5.0, 0.01)])
    triager = AudioTriager()
    short_triage = triager.triage(short_wav)
    assert short_triage.recommended_regime == AudioRegime.SHORT_CLIP

    noisy_wav = tmp_path / "noisy.wav"
    _write_tone_wav(noisy_wav, [(50.0, 0.4)])  # piso == pico -> SNR ~ 0
    noisy_triage = triager.triage(noisy_wav)
    assert noisy_triage.recommended_regime == AudioRegime.LOW_SNR_NOISY

    long_wav = tmp_path / "long.wav"
    _write_tone_wav(long_wav, [(20.0, 0.02), (30.0, 0.6)])
    long_triage = triager.triage(long_wav)
    assert long_triage.recommended_regime == AudioRegime.LONG_LIVE


def test_singing_aware_segmenter_detects_blocks_and_splits_long(tmp_path: Path) -> None:
    wav = tmp_path / "vocal.wav"
    _write_tone_wav(
        wav,
        [
            (3.0, 0.002),  # silêncio/piso
            (4.0, 0.6),    # trecho cantado 1
            (3.0, 0.002),  # pausa
            (26.0, 0.6),   # trecho longo > max_segment_seconds=12
            (2.0, 0.002),  # silêncio
        ],
    )
    segmenter = SingingAwareSegmenter(max_segment_seconds=12.0, padding_seconds=0.2)
    ranges = segmenter.segment(wav)
    assert len(ranges) >= 4
    # Primeiro bloco próximo de 3..7s
    assert 2.5 <= ranges[0][0] <= 3.2
    assert 6.8 <= ranges[0][1] <= 7.5
    # Todos respeitam teto aproximado
    for s, e in ranges:
        assert (e - s) <= 12.2
