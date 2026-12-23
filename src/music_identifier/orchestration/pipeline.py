"""Orquestrador híbrido ponta a ponta (Stage 0 -> Fast Path -> Deep Path -> Decision)."""

from __future__ import annotations

import logging
from enum import StrEnum
from pathlib import Path

from music_identifier.audio_pipeline.ingest import BlindAudioIngestor
from music_identifier.audio_pipeline.triage import AudioTriager
from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import (
    AudioInput,
    AudioTriage,
    IdentificationResult,
    VerificationReport,
)
from music_identifier.domain.policies import (
    AudioRegime,
    IdentificationStatus,
    LanguageCode,
)
from music_identifier.domain.ports import LyricSearchEnginePort
from music_identifier.fingerprinting.fast_path import FastPathOutcome, FastPathRunner
from music_identifier.infra.telemetry import PipelineTelemetry
from music_identifier.transcription.fuser import DualASRCommittee

logger = logging.getLogger("music_identifier.orchestration")


class PipelineProfile(StrEnum):
    """Perfil de execução controlando latência vs. profundidade."""

    FAST = "fast"
    BALANCED = "balanced"
    DEEP_LIVE = "deep_live"


class IdentificationOrchestrator:
    """Conecta Ingestão Blind, Triagem, Fast Path, Deep Path, Busca e Decisão."""

    def __init__(
        self,
        decision_engine: RegimeAwareDecisionEngine,
        ingestor: BlindAudioIngestor | None = None,
        triager: AudioTriager | None = None,
        fast_path: FastPathRunner | None = None,
        deep_asr: DualASRCommittee | None = None,
        lyric_engine: LyricSearchEnginePort | None = None,
    ) -> None:
        self._decision = decision_engine
        self._ingestor = ingestor or BlindAudioIngestor()
        self._triager = triager or AudioTriager()
        self._fast_path = fast_path
        self._deep_asr = deep_asr
        self._lyric_engine = lyric_engine

    def identify_file(
        self,
        source_path: Path | str,
        work_dir: Path | str,
        *,
        profile: PipelineProfile = PipelineProfile.BALANCED,
        language_hint: LanguageCode = LanguageCode.AUTO,
    ) -> IdentificationResult:
        """Executa o fluxo completo a partir de um arquivo de vídeo/áudio."""
        work_path = Path(work_dir)
        audio = self._ingestor.ingest(
            source_path=source_path,
            work_dir=work_path / "ingest",
            language_hint=language_hint,
        )
        return self.identify_audio(audio, work_dir=work_path, profile=profile)

    def identify_audio(
        self,
        audio: AudioInput,
        work_dir: Path | str,
        *,
        profile: PipelineProfile = PipelineProfile.BALANCED,
        triage: AudioTriage | None = None,
    ) -> IdentificationResult:
        """Executa Stage 0..4 sobre um AudioInput já ingerido em modo blind."""
        telemetry = PipelineTelemetry(opaque_id=audio.opaque_id)
        work_path = Path(work_dir)

        with telemetry.track("triage") as details:
            active_triage = triage if triage is not None else self._triager.triage(audio.audio_path)
            details["regime"] = active_triage.recommended_regime.value
            details["should_run_cass"] = active_triage.should_run_cass

        fast_outcome = FastPathOutcome()
        if profile != PipelineProfile.DEEP_LIVE and self._fast_path is not None:
            with telemetry.track("fast_path") as details:
                try:
                    fast_outcome = self._fast_path.run(
                        audio=audio,
                        triage=active_triage,
                        output_dir=str(work_path / "cass"),
                    )
                    details["used_cass"] = fast_outcome.used_cass
                    details["candidates"] = len(fast_outcome.candidates)
                except Exception as exc:
                    details["error"] = str(exc)
                    logger.warning("Fast Path falhou, seguindo para Deep Path: %s", exc)

            fp_report = VerificationReport(
                opaque_id=audio.opaque_id,
                candidates=fast_outcome.candidates,
                providers_used=fast_outcome.providers_used,
                providers_degraded=fast_outcome.providers_degraded,
            )
            fp_decision = self._decision.decide(
                fp_report,
                regime=AudioRegime.FAST_PATH_RECORDED,
                duration_seconds=active_triage.duration_seconds,
            )
            if fp_decision.status == IdentificationStatus.CONFIRMED:
                return fp_decision.model_copy(update={"timings": telemetry.timings})
            if profile == PipelineProfile.FAST:
                return fp_decision.model_copy(update={"timings": telemetry.timings})

        # Fallback (ou rota principal em DEEP_LIVE): Stage 2 + Stage 3
        if self._deep_asr is None or self._lyric_engine is None:
            fallback_report = VerificationReport(
                opaque_id=audio.opaque_id,
                candidates=fast_outcome.candidates,
                providers_used=fast_outcome.providers_used,
                providers_degraded=fast_outcome.providers_degraded,
            )
            decision = self._decision.decide(
                fallback_report,
                regime=active_triage.recommended_regime,
                duration_seconds=active_triage.duration_seconds,
            )
            return decision.model_copy(
                update={
                    "reason": (
                        f"{decision.reason} (Deep Path não configurado neste orquestrador)"
                    ),
                    "timings": telemetry.timings,
                }
            )

        bundle, diag = self._deep_asr.run(
            audio=audio,
            output_dir=str(work_path / "stems"),
            telemetry=telemetry,
        )

        with telemetry.track("lyric_search") as details:
            lyric_report = self._lyric_engine.identify_from_transcript(bundle)
            details["queries"] = lyric_report.queries_executed
            details["candidates"] = len(lyric_report.candidates)
            details["stopped_early"] = lyric_report.stopped_early

        # Confirmação cruzada quando o Fast Path trouxe candidatos fracos
        if fast_outcome.candidates:
            combined_candidates = self._decision.fuse_hybrid_candidates(
                fast_outcome.candidates,
                lyric_report.candidates,
            )
            final_report = VerificationReport(
                opaque_id=audio.opaque_id,
                queries_executed=lyric_report.queries_executed,
                candidates=combined_candidates,
                providers_used=tuple(
                    sorted(set(fast_outcome.providers_used) | set(lyric_report.providers_used))
                ),
                providers_degraded=tuple(
                    sorted(
                        set(fast_outcome.providers_degraded)
                        | set(lyric_report.providers_degraded)
                    )
                ),
                stopped_early=lyric_report.stopped_early,
            )
            decision_regime: AudioRegime = (
                AudioRegime.LONG_LIVE
                if active_triage.recommended_regime == AudioRegime.UNKNOWN
                else active_triage.recommended_regime
            )
        else:
            final_report = lyric_report
            decision_regime = active_triage.recommended_regime

        with telemetry.track("decision") as details:
            final_decision = self._decision.decide(
                final_report,
                regime=decision_regime,
                duration_seconds=active_triage.duration_seconds,
            )
            details["status"] = final_decision.status.value
            details["escalated_separation"] = diag.escalated_to_fallback

        return final_decision.model_copy(update={"timings": telemetry.timings})
