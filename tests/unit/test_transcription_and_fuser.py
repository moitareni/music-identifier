"""Testes unitários do filtro de alucinação, adapters ASR, TranscriptFuser e DualASRCommittee."""

from __future__ import annotations

from typing import Any

from music_identifier.audio_pipeline.separators import (
    BSRoFormerEnsembleSeparator,
    MelBandRoFormerSeparator,
)
from music_identifier.domain.models import AudioInput, Stem, TranscriptSegment, WordToken
from music_identifier.domain.policies import LanguageCode
from music_identifier.infra.telemetry import PipelineTelemetry
from music_identifier.transcription.fuser import DualASRCommittee, TranscriptFuser
from music_identifier.transcription.hallucination_filter import HallucinationFilter
from music_identifier.transcription.qwen_asr_adapter import QwenASRTranscriber
from music_identifier.transcription.whisper_adapter import WhisperTranscriber


class _FakeWorker:
    worker_name = "fake"

    def __init__(self, responses: dict[str, list[dict[str, object]]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[tuple[str, dict[str, object]]] = []

    def is_available(self) -> bool:
        return True

    def run_task(self, task_name: str, payload: dict[str, object]) -> dict[str, object]:
        self.calls.append((task_name, payload))
        return self._responses[task_name].pop(0)


def test_hallucination_filter_blocks_noise_and_keeps_lyrics() -> None:
    flt = HallucinationFilter()
    segments = [
        TranscriptSegment(
            start=0.0,
            end=17.0,
            text="Acrópole é um movimento filosófico internacional",
            asr_engine="w",
        ),
        TranscriptSegment(
            start=18.0,
            end=24.0,
            text="Olá nome olá nome olá nome olá nome",
            asr_engine="w",
        ),
        TranscriptSegment(
            start=25.0,
            end=28.0,
            text="RRRRRRRRRRRR",
            asr_engine="w",
        ),
        TranscriptSegment(
            start=30.0,
            end=35.0,
            text="Não quero controlar",
            asr_engine="qwen3-asr-1.7b",
        ),
        TranscriptSegment(
            start=40.0,
            end=45.0,
            text="Eu quero voltar",
            asr_engine="w",
            compression_ratio=3.2,
        ),
        TranscriptSegment(
            start=50.0,
            end=51.0,
            text="ah oi",
            asr_engine="w",
            words=(
                WordToken(text="ah", start=50.0, end=50.5, prob=0.05),
                WordToken(text="oi", start=50.5, end=51.0, prob=0.08),
            ),
        ),
    ]
    kept, dropped = flt.filter_segments(segments)
    assert len(kept) == 1
    assert kept[0].text == "Não quero controlar"
    assert len(dropped) == 5


def test_whisper_and_qwen_adapters_and_fuser_preserve_qwen_hit() -> None:
    worker = _FakeWorker(
        {
            "transcribe_whisper": [
                {
                    "segments": [
                        {
                            "start": 30.0,
                            "end": 33.0,
                            "text": "Eu não quero um coproló!",
                            "asr_engine": "whisper-large-v3",
                            "avg_logprob": -0.52,
                            "words": [
                                {"text": "Eu", "start": 30.0, "end": 30.4, "prob": 0.9},
                                {"text": "coproló", "start": 31.5, "end": 32.5, "prob": 0.25},
                            ],
                        }
                    ]
                }
            ],
            "transcribe_qwen": [
                {
                    "segments": [
                        {
                            "start": 30.7,
                            "end": 36.5,
                            "text": "Não quero controlar.",
                            "asr_engine": "qwen3-asr-1.7b",
                            "words": [],
                        }
                    ]
                }
            ],
        }
    )
    stem = Stem(kind="vocals", path="/tmp/nonexistent.wav", sample_rate=16000, model_name="mel")
    w_segs = WhisperTranscriber(worker).transcribe(stem, language=LanguageCode.PT)
    q_segs = QwenASRTranscriber(worker).transcribe(
        stem,
        language=LanguageCode.PT,
        segments=[(30.7, 36.5)],
    )

    assert worker.calls[0][1]["word_timestamps"] is True
    assert worker.calls[1][1]["segments"] == [[30.7, 36.5]]

    fuser = TranscriptFuser()
    bundle, diag = fuser.fuse(
        opaque_id="show1",
        language=LanguageCode.PT,
        duration_seconds=95.0,
        segments_by_engine={"whisper-large-v3": w_segs, "qwen3-asr-1.7b": q_segs},
    )
    assert any("controlar" in s.text.lower() for s in bundle.segments)
    assert diag.kept_segments == 2
    assert diag.should_escalate_separation is True


def test_dual_asr_committee_escalates_conditionally_to_bs_roformer() -> None:
    stem_entry: dict[str, Any] = {
        "stems": [
            {
                "kind": "vocals",
                "path": "/tmp/nonexistent_stem.wav",
                "sample_rate": 16000,
                "model_name": "vocals_mel_band_roformer.ckpt",
            }
        ]
    }
    worker = _FakeWorker(
        {
            "separate_vocals": [stem_entry, stem_entry],
            "transcribe_whisper": [
                {
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 5.0,
                            "text": "Obrigado por assistir",
                            "asr_engine": "whisper-large-v3",
                        }
                    ]
                },
                {
                    "segments": [
                        {
                            "start": 10.0,
                            "end": 16.0,
                            "text": "Prefiro arriscar do que nunca sentir",
                            "asr_engine": "whisper-large-v3",
                        }
                    ]
                },
            ],
            "transcribe_qwen": [
                {"segments": []},
                {
                    "segments": [
                        {
                            "start": 30.0,
                            "end": 35.0,
                            "text": "Não quero controlar",
                            "asr_engine": "qwen3-asr-1.7b",
                        }
                    ]
                },
            ],
        }
    )

    committee = DualASRCommittee(
        primary_separator=MelBandRoFormerSeparator(worker),
        fallback_separator=BSRoFormerEnsembleSeparator(worker),
        whisper=WhisperTranscriber(worker),
        qwen=QwenASRTranscriber(worker),
    )
    telemetry = PipelineTelemetry(opaque_id="clip-esc")
    audio = AudioInput(
        opaque_id="clip-esc",
        audio_path="/tmp/mix.wav",
        duration_seconds=60.0,
        language_hint=LanguageCode.PT,
    )
    bundle, diag = committee.run(audio, output_dir="/tmp/stems", telemetry=telemetry)
    assert diag.escalated_to_fallback is True
    assert diag.dropped_hallucinations == 1
    assert any("arriscar" in s.text.lower() for s in bundle.segments)
    assert any("controlar" in s.text.lower() for s in bundle.segments)
    stage_names = [t.stage for t in telemetry.timings]
    assert "separate_primary" in stage_names
    assert "separate_fallback" in stage_names
