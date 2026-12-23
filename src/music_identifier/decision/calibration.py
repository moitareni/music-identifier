"""Calibração empírica de limiares via curva Risco-Cobertura."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import ScoredCandidate, VerificationReport
from music_identifier.domain.policies import (
    AudioRegime,
    IdentificationStatus,
    ThresholdConfig,
)


class CalibrationSample(BaseModel):
    """Amostra rotulada contendo os candidatos já pontuados para um caso cego."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(min_length=1)
    regime: AudioRegime
    expected_key: str | None = None
    candidates: tuple[ScoredCandidate, ...] = ()
    duration_seconds: float | None = None


class RiskCoveragePoint(BaseModel):
    """Um ponto na curva Risco-Cobertura para um dado limiar de confirmação."""

    model_config = ConfigDict(frozen=True)

    threshold: float
    confirmed_count: int
    precision_at_confirmed: float
    coverage: float
    false_positives: int
    top3_recall: float


class CalibrationReport(BaseModel):
    """Relatório completo da calibração de limiares."""

    model_config = ConfigDict(frozen=True)

    recommended: ThresholdConfig
    curve: tuple[RiskCoveragePoint, ...]
    selected_precision: float
    selected_coverage: float
    false_positives: int
    samples_evaluated: int


class ThresholdCalibrator:
    """Otimiza limiares de confirmação buscando precisão alvo e zero falsos positivos."""

    def _build_candidate_config(
        self,
        base: ThresholdConfig,
        threshold: float,
    ) -> ThresholdConfig:
        short_thr = min(0.96, round(threshold + 0.06, 2))
        noisy_thr = min(0.96, round(threshold + 0.08, 2))
        return base.model_copy(
            update={
                "long_confirmed_score": max(base.long_candidates_score + 0.02, threshold),
                "short_confirmed_score": max(base.short_candidates_score + 0.02, short_thr),
                "noisy_confirmed_score": max(base.noisy_candidates_score + 0.02, noisy_thr),
            }
        )

    def _evaluate_threshold(
        self,
        samples: Sequence[CalibrationSample],
        config: ThresholdConfig,
        threshold: float,
    ) -> RiskCoveragePoint:
        engine = RegimeAwareDecisionEngine(config)
        confirmed = 0
        correct_confirmed = 0
        false_positives = 0
        positives = 0
        top3_hits = 0

        for sample in samples:
            if sample.expected_key is not None:
                positives += 1
            report = VerificationReport(
                opaque_id=sample.case_id,
                candidates=sample.candidates,
            )
            decision = engine.decide(
                report,
                regime=sample.regime,
                duration_seconds=sample.duration_seconds,
            )
            top3_keys = {c.identity.canonical_key for c in decision.candidates[:3]}
            if sample.expected_key is not None and sample.expected_key in top3_keys:
                top3_hits += 1

            if decision.status == IdentificationStatus.CONFIRMED:
                confirmed += 1
                pred_key = (
                    decision.top_match.identity.canonical_key
                    if decision.top_match is not None
                    else None
                )
                if sample.expected_key is not None and pred_key == sample.expected_key:
                    correct_confirmed += 1
                else:
                    false_positives += 1

        total = len(samples)
        precision = (correct_confirmed / confirmed) if confirmed > 0 else 1.0
        coverage = (confirmed / total) if total > 0 else 0.0
        top3_recall = (top3_hits / positives) if positives > 0 else 0.0

        return RiskCoveragePoint(
            threshold=round(threshold, 2),
            confirmed_count=confirmed,
            precision_at_confirmed=round(precision, 4),
            coverage=round(coverage, 4),
            false_positives=false_positives,
            top3_recall=round(top3_recall, 4),
        )

    def calibrate(
        self,
        samples: Sequence[CalibrationSample],
        base_thresholds: ThresholdConfig | None = None,
        target_precision: float = 0.95,
        max_false_positives: int = 0,
        min_samples_for_calibrated: int = 20,
    ) -> CalibrationReport:
        base = base_thresholds or ThresholdConfig()
        if not samples:
            return CalibrationReport(
                recommended=base.model_copy(update={"calibrated": False}),
                curve=(),
                selected_precision=1.0,
                selected_coverage=0.0,
                false_positives=0,
                samples_evaluated=0,
            )

        grid = [round(0.50 + 0.02 * i, 2) for i in range(22)]  # 0.50 .. 0.92
        curve: list[RiskCoveragePoint] = []
        chosen_point: RiskCoveragePoint | None = None
        chosen_cfg: ThresholdConfig | None = None

        for thr in grid:
            candidate_cfg = self._build_candidate_config(base, thr)
            point = self._evaluate_threshold(samples, candidate_cfg, thr)
            curve.append(point)
            if (
                chosen_point is None
                and point.precision_at_confirmed >= target_precision
                and point.false_positives <= max_false_positives
            ):
                chosen_point = point
                chosen_cfg = candidate_cfg

        if chosen_point is None or chosen_cfg is None:
            chosen_point = curve[-1]
            chosen_cfg = self._build_candidate_config(base, chosen_point.threshold)

        recommended = chosen_cfg.model_copy(
            update={"calibrated": len(samples) >= min_samples_for_calibrated}
        )
        return CalibrationReport(
            recommended=recommended,
            curve=tuple(curve),
            selected_precision=chosen_point.precision_at_confirmed,
            selected_coverage=chosen_point.coverage,
            false_positives=chosen_point.false_positives,
            samples_evaluated=len(samples),
        )


def save_thresholds_yaml(config: ThresholdConfig, path: Path | str) -> None:
    """Persiste um ThresholdConfig validado em YAML legível."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Limiares de decisão gerados por ThresholdCalibrator\n"
        f"# calibrated={config.calibrated}\n"
    )
    body = yaml.safe_dump(config.model_dump(), sort_keys=False, allow_unicode=True)
    target.write_text(header + body, encoding="utf-8")
