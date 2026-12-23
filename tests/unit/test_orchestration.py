"""Testes do IdentificationOrchestrator híbrido (curto-circuito, cruzamento, fallback, perfis)."""

from __future__ import annotations

from pathlib import Path

from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import (
    AudioInput,
    AudioTriage,
    ScoredCandidate,
    TrackIdentity,
    TranscriptBundle,
    VerificationReport,
)
from music_identifier.domain.policies import AudioRegime, IdentificationStatus
from music_identifier.fingerprinting.fast_path import FastPathOutcome
from music_identifier.orchestration import IdentificationOrchestrator, PipelineProfile
from music_identifier.transcription.fuser import FusionDiagnostics


class _StubFastPath:
    def __init__(self, outcome: FastPathOutcome | Exception) -> None:
        self._outcome = outcome
        self.calls = 0

    def run(
        self,
        audio: AudioInput,
        triage: AudioTriage,
        output_dir: str,
        *,
        force_cass: bool = False,
    ) -> FastPathOutcome:
        self.calls += 1
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class _StubDeepASR:
    def __init__(self) -> None:
        self.calls = 0

    def run(
        self,
        audio: AudioInput,
        output_dir: str,
        telemetry: object = None,
    ) -> tuple[TranscriptBundle, FusionDiagnostics]:
        self.calls += 1
        bundle = TranscriptBundle(
            opaque_id=audio.opaque_id,
            duration_seconds=audio.duration_seconds,
        )
        diag = FusionDiagnostics(
            kept_segments=4,
            dropped_hallucinations=0,
            engines_used=("whisper-large-v3", "qwen3-asr-1.7b"),
            cross_asr_overlap_ratio=0.75,
        )
        return bundle, diag


class _StubLyricEngine:
    def __init__(self, report: VerificationReport) -> None:
        self._report = report
        self.calls = 0

    def identify_from_transcript(self, bundle: TranscriptBundle) -> VerificationReport:
        self.calls += 1
        return self._report


def _audio_and_triage(tmp_path: Path) -> tuple[AudioInput, AudioTriage]:
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"WAV")
    audio = AudioInput(opaque_id="id-1", audio_path=str(wav), duration_seconds=90.0)
    triage = AudioTriage(duration_seconds=90.0, recommended_regime=AudioRegime.LONG_LIVE)
    return audio, triage


def test_balanced_short_circuits_on_strong_fast_path(tmp_path: Path) -> None:
    audio, triage = _audio_and_triage(tmp_path)
    sentir = ScoredCandidate(
        identity=TrackIdentity(artist="Bullet Bane", track="Sentir"),
        total_score=0.90,
        distinct_time_regions=2,
        providers=("shazam",),
    )
    fp = _StubFastPath(FastPathOutcome(candidates=(sentir,), providers_used=("shazam",)))
    deep = _StubDeepASR()
    lyrics = _StubLyricEngine(VerificationReport(opaque_id="id-1"))

    orch = IdentificationOrchestrator(
        decision_engine=RegimeAwareDecisionEngine(),
        fast_path=fp,  # type: ignore[arg-type]
        deep_asr=deep,  # type: ignore[arg-type]
        lyric_engine=lyrics,
    )
    res = orch.identify_audio(audio, tmp_path, profile=PipelineProfile.BALANCED, triage=triage)
    assert res.status == IdentificationStatus.CONFIRMED
    assert res.top_match is not None and res.top_match.identity.track == "Sentir"
    assert fp.calls == 1
    assert deep.calls == 0
    assert lyrics.calls == 0
    assert [t.stage for t in res.timings] == ["triage", "fast_path"]


def test_weak_fast_path_plus_partial_deep_path_cross_confirms(tmp_path: Path) -> None:
    audio, triage = _audio_and_triage(tmp_path)
    ident = TrackIdentity(artist="Bullet Bane", track="Sentir")
    fp = _StubFastPath(
        FastPathOutcome(
            candidates=(
                ScoredCandidate(
                    identity=ident,
                    total_score=0.58,
                    distinct_time_regions=1,
                    providers=("shazam",),
                ),
            ),
            providers_used=("shazam",),
        )
    )
    deep = _StubDeepASR()
    lyrics = _StubLyricEngine(
        VerificationReport(
            opaque_id="id-1",
            queries_executed=5,
            candidates=(
                ScoredCandidate(
                    identity=ident,
                    total_score=0.58,
                    distinct_time_regions=1,
                    providers=("searxng",),
                ),
            ),
            providers_used=("searxng",),
        )
    )
    orch = IdentificationOrchestrator(
        decision_engine=RegimeAwareDecisionEngine(),
        fast_path=fp,  # type: ignore[arg-type]
        deep_asr=deep,  # type: ignore[arg-type]
        lyric_engine=lyrics,
    )
    res = orch.identify_audio(audio, tmp_path, profile=PipelineProfile.BALANCED, triage=triage)
    assert res.status == IdentificationStatus.CONFIRMED
    assert res.top_match is not None
    assert res.top_match.total_score >= 0.72
    assert res.top_match.corroboration_score == 1.0
    assert fp.calls == 1 and deep.calls == 1 and lyrics.calls == 1


def test_fast_path_error_falls_back_to_deep_path(tmp_path: Path) -> None:
    audio, triage = _audio_and_triage(tmp_path)
    ident = TrackIdentity(artist="Bullet Bane", track="Sentir")
    fp = _StubFastPath(RuntimeError("shazam offline"))
    deep = _StubDeepASR()
    lyrics = _StubLyricEngine(
        VerificationReport(
            opaque_id="id-1",
            candidates=(
                ScoredCandidate(
                    identity=ident,
                    total_score=0.84,
                    distinct_time_regions=3,
                    providers=("local_index",),
                ),
            ),
            providers_used=("local_index",),
        )
    )
    orch = IdentificationOrchestrator(
        decision_engine=RegimeAwareDecisionEngine(),
        fast_path=fp,  # type: ignore[arg-type]
        deep_asr=deep,  # type: ignore[arg-type]
        lyric_engine=lyrics,
    )
    res = orch.identify_audio(audio, tmp_path, profile=PipelineProfile.BALANCED, triage=triage)
    assert res.status == IdentificationStatus.CONFIRMED
    assert fp.calls == 1 and deep.calls == 1 and lyrics.calls == 1


def test_profiles_fast_and_deep_live(tmp_path: Path) -> None:
    audio, triage = _audio_and_triage(tmp_path)
    fp = _StubFastPath(FastPathOutcome())
    deep = _StubDeepASR()
    lyrics = _StubLyricEngine(VerificationReport(opaque_id="id-1"))

    orch = IdentificationOrchestrator(
        decision_engine=RegimeAwareDecisionEngine(),
        fast_path=fp,  # type: ignore[arg-type]
        deep_asr=deep,  # type: ignore[arg-type]
        lyric_engine=lyrics,
    )

    res_fast = orch.identify_audio(audio, tmp_path, profile=PipelineProfile.FAST, triage=triage)
    assert res_fast.status == IdentificationStatus.UNIDENTIFIED
    assert fp.calls == 1 and deep.calls == 0

    res_deep = orch.identify_audio(
        audio,
        tmp_path,
        profile=PipelineProfile.DEEP_LIVE,
        triage=triage,
    )
    assert res_deep.status == IdentificationStatus.UNIDENTIFIED
    assert fp.calls == 1 and deep.calls == 1 and lyrics.calls == 1
