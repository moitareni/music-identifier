"""Testes unitários para QueryPlanner (filtros, consenso cross-ASR e ondas)."""

from __future__ import annotations

from music_identifier.domain.models import TranscriptBundle, TranscriptSegment, WordToken
from music_identifier.domain.policies import LanguageCode
from music_identifier.lyric_search_engine.phonetic import PTBRProfile
from music_identifier.lyric_search_engine.query_planner import QueryPlanner


def test_filter_segments_drops_hallucinations_and_loops() -> None:
    profile = PTBRProfile()
    planner = QueryPlanner()
    bundle = TranscriptBundle(
        opaque_id="t1",
        language=LanguageCode.PT,
        segments=(
            TranscriptSegment(start=0.0, end=3.0, text="Obrigado por assistir", asr_engine="w"),
            TranscriptSegment(
                start=5.0,
                end=10.0,
                text="Eu quero voltar eu quero voltar",
                asr_engine="w",
                compression_ratio=3.1,
            ),
            TranscriptSegment(
                start=15.0,
                end=20.0,
                text="Prefiro arriscar do que nunca sentir",
                asr_engine="w",
            ),
        ),
    )
    kept = planner.filter_segments(bundle, profile)
    assert len(kept) == 1
    assert "arriscar" in kept[0].text


def test_cross_asr_consensus_and_wave_planning() -> None:
    profile = PTBRProfile()
    planner = QueryPlanner()
    bundle = TranscriptBundle(
        opaque_id="t2",
        language=LanguageCode.PT,
        segments=(
            TranscriptSegment(
                start=0.0,
                end=6.0,
                text="prefiro arriscar do que nunca sentir",
                asr_engine="whisper",
                words=(
                    WordToken(text="prefiro", start=0.0, end=1.0, prob=0.95),
                    WordToken(text="arriscar", start=1.0, end=2.0, prob=0.92),
                    WordToken(text="sentir", start=4.0, end=5.0, prob=0.90),
                ),
            ),
            TranscriptSegment(
                start=0.5,
                end=6.5,
                text="prefiro arriscar do que nunca sentir",
                asr_engine="qwen",
            ),
            TranscriptSegment(
                start=35.0,
                end=42.0,
                text="nao quero controlar minha mente",
                asr_engine="qwen",
            ),
        ),
        engines_used=("whisper", "qwen"),
    )
    windows = planner.extract_windows(bundle, profile)
    assert windows
    assert any(w.cross_asr_agreement >= 0.75 for w in windows)
    assert any(w.word_prob_geo is not None and w.word_prob_geo > 0.85 for w in windows)

    wave1 = planner.plan_wave(windows, wave=1, sites=("letras.mus.br",), budget=4)
    assert wave1
    assert any(q.lane == "consensus" for q in wave1)
    assert any(q.paired for q in wave1)

    seen = frozenset(f"{q.site}::{q.text}" for q in wave1)
    wave2 = planner.plan_wave(
        windows,
        wave=2,
        sites=("letras.mus.br", "vagalume.com.br"),
        budget=4,
        already_queried=seen,
    )
    assert wave2
    assert all(q.lane == "relaxed" for q in wave2)
