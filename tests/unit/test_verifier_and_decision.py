"""Testes unitários para DeepLyricVerifier e RegimeAwareDecisionEngine."""

from __future__ import annotations

from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import (
    LyricDocument,
    ScoredCandidate,
    TrackIdentity,
    TranscriptBundle,
    TranscriptSegment,
    VerificationReport,
)
from music_identifier.domain.policies import AudioRegime, IdentificationStatus, LanguageCode
from music_identifier.lyric_search_engine.federation import FusedCandidate
from music_identifier.lyric_search_engine.phonetic import PTBRProfile
from music_identifier.lyric_search_engine.verifier import DeepLyricVerifier


def test_verifier_promotes_correct_song_over_generic_cliche() -> None:
    profile = PTBRProfile()
    verifier = DeepLyricVerifier()
    bundle = TranscriptBundle(
        opaque_id="b1",
        language=LanguageCode.PT,
        duration_seconds=120.0,
        segments=(
            TranscriptSegment(
                start=2.0,
                end=8.0,
                text="Ei eu acho que já vi",
                asr_engine="whisper",
            ),
            TranscriptSegment(
                start=16.0,
                end=22.0,
                text="Prefiro arriscar do que nunca senti",
                asr_engine="whisper",
            ),
            TranscriptSegment(
                start=55.0,
                end=62.0,
                text="Coração gentil",
                asr_engine="whisper",
            ),
            TranscriptSegment(
                start=85.0,
                end=92.0,
                text="Não quero controlar",
                asr_engine="qwen",
            ),
        ),
        engines_used=("whisper", "qwen"),
    )

    good_id = TrackIdentity(artist="Bullet Bane", track="Sentir")
    good_doc = LyricDocument(
        identity=good_id,
        source="test",
        raw_lyrics=(
            "Ei eu acho que já vi\n"
            "Prefiro arriscar do que nunca sentir\n"
            "O que o coração sentir\n"
            "Não quero controlar"
        ),
    )
    bad_id = TrackIdentity(artist="Outro", track="Genérica")
    bad_doc = LyricDocument(
        identity=bad_id,
        source="test",
        raw_lyrics="Eu não quero mais amar\nPorque o coração chorou sozinho",
    )

    good_score = verifier.verify(
        bundle,
        FusedCandidate(good_id, 0.02, (), (), ("searxng",), 2),
        good_doc,
        profile,
    )
    bad_score = verifier.verify(
        bundle,
        FusedCandidate(bad_id, 0.02, (), (), ("searxng",), 1),
        bad_doc,
        profile,
    )

    assert good_score.total_score > 0.72
    assert good_score.distinct_time_regions >= 2
    assert good_score.total_score > bad_score.total_score * 2.0


def test_decision_engine_three_states() -> None:
    engine = RegimeAwareDecisionEngine()
    a = TrackIdentity(artist="A", track="Um")
    b = TrackIdentity(artist="B", track="Dois")

    confirmed = engine.decide(
        VerificationReport(
            opaque_id="c1",
            candidates=(
                ScoredCandidate(identity=a, total_score=0.85, distinct_time_regions=3),
                ScoredCandidate(identity=b, total_score=0.30, distinct_time_regions=1),
            ),
        ),
        regime=AudioRegime.LONG_LIVE,
    )
    assert confirmed.status == IdentificationStatus.CONFIRMED
    assert confirmed.top_match is not None and confirmed.top_match.identity == a

    ambiguous = engine.decide(
        VerificationReport(
            opaque_id="c2",
            candidates=(
                ScoredCandidate(identity=a, total_score=0.76, distinct_time_regions=2),
                ScoredCandidate(identity=b, total_score=0.68, distinct_time_regions=2),
            ),
        ),
        regime=AudioRegime.LONG_LIVE,
    )
    assert ambiguous.status == IdentificationStatus.CANDIDATES
    assert len(ambiguous.candidates) == 2
    assert ambiguous.top_match is None

    unidentified = engine.decide(
        VerificationReport(
            opaque_id="c3",
            candidates=(ScoredCandidate(identity=a, total_score=0.25, distinct_time_regions=1),),
        ),
        regime=AudioRegime.LONG_LIVE,
    )
    assert unidentified.status == IdentificationStatus.UNIDENTIFIED
