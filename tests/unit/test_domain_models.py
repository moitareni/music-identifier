"""Testes unitários para os DTOs e políticas do domínio puro."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from music_identifier.domain.models import (
    AudioInput,
    QueryWindow,
    TrackIdentity,
    TranscriptBundle,
    TranscriptSegment,
    WordToken,
    canonicalize_text,
)
from music_identifier.domain.policies import LanguageCode, ThresholdConfig


def test_audio_input_forbids_metadata_leakage() -> None:
    with pytest.raises(ValidationError):
        AudioInput.model_validate(
            {
                "opaque_id": "abc123",
                "audio_path": "clip.wav",
                "title": "Bullet Bane - Sentir",
            }
        )


def test_audio_input_valid_and_frozen() -> None:
    item = AudioInput(opaque_id="clip-01", audio_path="clip.wav", duration_seconds=60.0)
    assert item.language_hint == LanguageCode.AUTO
    with pytest.raises(ValidationError):
        item.opaque_id = "mutated"  # type: ignore[misc]


def test_canonicalize_text_and_track_identity() -> None:
    assert canonicalize_text("Coração — Gentil!") == "coracao gentil"
    identity = TrackIdentity(artist="Bullet Bane", track="Sentir!")
    assert identity.canonical_key == "bullet bane::sentir"


def test_transcript_bundle_helpers() -> None:
    bundle = TranscriptBundle(
        opaque_id="s1",
        language=LanguageCode.PT,
        segments=(
            TranscriptSegment(
                start=0.0,
                end=2.0,
                text="Eu quero sentir",
                asr_engine="whisper-large-v3",
                words=(WordToken(text="Eu", start=0.0, end=0.5, prob=0.9),),
            ),
            TranscriptSegment(
                start=30.0,
                end=35.0,
                text="Não quero controlar",
                asr_engine="qwen3-asr-1.7b",
            ),
        ),
        engines_used=("whisper-large-v3", "qwen3-asr-1.7b"),
    )
    assert bundle.total_words == 6
    assert len(bundle.segments_by_engine("qwen3-asr-1.7b")) == 1
    assert len(bundle.segments_by_engine("inexistente")) == 0


def test_query_window_text_property() -> None:
    win = QueryWindow(
        words=("prefiro", "arriscar", "do", "que"),
        lane="distinctiveness",
        confidence=0.6,
        distinctiveness=0.9,
    )
    assert win.text == "prefiro arriscar do que"


def test_threshold_config_ordering_validation() -> None:
    cfg = ThresholdConfig()
    assert cfg.long_confirmed_score > cfg.long_candidates_score
    with pytest.raises(ValidationError):
        ThresholdConfig(long_confirmed_score=0.4, long_candidates_score=0.5)
    with pytest.raises(ValidationError):
        ThresholdConfig(short_min_margin=0.9)
