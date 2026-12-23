"""Motor de decisão seletiva em 3 estados com limiares adaptativos por regime."""

from __future__ import annotations

from collections.abc import Sequence

from music_identifier.domain.models import (
    IdentificationResult,
    ScoredCandidate,
    VerificationReport,
)
from music_identifier.domain.policies import (
    AudioRegime,
    IdentificationStatus,
    ThresholdConfig,
)


def _compute_margin(candidates: Sequence[ScoredCandidate]) -> float | None:
    if not candidates:
        return None
    top = candidates[0].total_score
    if len(candidates) == 1:
        return 10.0 if top > 0 else 1.0
    second = max(candidates[1].total_score, 0.01)
    return round(top / second, 4)


class RegimeAwareDecisionEngine:
    """Classifica candidatos verificados em CONFIRMED, CANDIDATES ou UNIDENTIFIED."""

    def __init__(self, thresholds: ThresholdConfig | None = None) -> None:
        self._thresholds = thresholds or ThresholdConfig()

    def _effective_regime(self, regime: AudioRegime, duration_seconds: float | None) -> AudioRegime:
        if regime != AudioRegime.UNKNOWN:
            return regime
        if duration_seconds is not None and duration_seconds < 45.0:
            return AudioRegime.SHORT_CLIP
        return AudioRegime.LONG_LIVE

    def _regime_rules(self, regime: AudioRegime) -> tuple[float, float, float, int]:
        """Retorna (confirmed_score, candidates_score, min_margin, min_evidence_count)."""
        t = self._thresholds
        if regime == AudioRegime.SHORT_CLIP:
            return (t.short_confirmed_score, t.short_candidates_score, t.short_min_margin, 1)
        if regime == AudioRegime.LOW_SNR_NOISY:
            return (
                t.noisy_confirmed_score,
                t.noisy_candidates_score,
                t.noisy_min_margin,
                t.noisy_min_ordered_matches,
            )
        if regime == AudioRegime.FAST_PATH_RECORDED:
            return (0.75, 0.45, 1.5, 1)
        return (
            t.long_confirmed_score,
            t.long_candidates_score,
            t.long_min_margin,
            t.long_min_regions,
        )

    def is_confirmed(
        self,
        candidates: Sequence[ScoredCandidate],
        regime: AudioRegime = AudioRegime.LONG_LIVE,
        duration_seconds: float | None = None,
    ) -> bool:
        """Atalho booleano para early stopping na Onda 1 do LyricSearchEngine."""
        dummy_report = VerificationReport(opaque_id="check", candidates=tuple(candidates))
        decision = self.decide(dummy_report, regime=regime, duration_seconds=duration_seconds)
        return decision.status == IdentificationStatus.CONFIRMED

    def fuse_hybrid_candidates(
        self,
        fast_candidates: Sequence[ScoredCandidate],
        deep_candidates: Sequence[ScoredCandidate],
    ) -> tuple[ScoredCandidate, ...]:
        """Funde candidatos do Fast Path e Deep Path com bônus de confirmação cruzada."""
        fast_map = {c.identity.canonical_key: c for c in fast_candidates}
        deep_map = {c.identity.canonical_key: c for c in deep_candidates}
        all_keys = set(fast_map) | set(deep_map)

        fused: list[ScoredCandidate] = []
        for key in all_keys:
            f_cand = fast_map.get(key)
            d_cand = deep_map.get(key)
            if f_cand is not None and d_cand is not None:
                combined = min(
                    1.0,
                    max(f_cand.total_score, d_cand.total_score)
                    + 0.25 * min(f_cand.total_score, d_cand.total_score),
                )
                providers = tuple(sorted(set(f_cand.providers) | set(d_cand.providers)))
                urls = tuple(sorted(set(f_cand.urls) | set(d_cand.urls)))
                evidences = tuple((list(f_cand.evidences) + list(d_cand.evidences))[:12])
                fused.append(
                    ScoredCandidate(
                        identity=d_cand.identity,
                        total_score=round(combined, 4),
                        lexical_score=d_cand.lexical_score,
                        phonetic_score=d_cand.phonetic_score,
                        temporal_score=d_cand.temporal_score,
                        corroboration_score=1.0,
                        distinct_time_regions=max(
                            2,
                            f_cand.distinct_time_regions + d_cand.distinct_time_regions,
                        ),
                        monotonic_matches=d_cand.monotonic_matches,
                        providers=providers,
                        evidences=evidences,
                        urls=urls,
                    )
                )
            elif d_cand is not None:
                fused.append(d_cand)
            elif f_cand is not None:
                fused.append(f_cand)

        fused.sort(key=lambda c: -c.total_score)
        return tuple(fused)

    def decide(
        self,
        report: VerificationReport,
        regime: AudioRegime,
        duration_seconds: float | None = None,
    ) -> IdentificationResult:
        eff_regime = self._effective_regime(regime, duration_seconds)
        ranked = sorted(report.candidates, key=lambda c: -c.total_score)
        top3 = tuple(ranked[:3])

        if not top3:
            return IdentificationResult(
                opaque_id=report.opaque_id,
                status=IdentificationStatus.UNIDENTIFIED,
                regime=eff_regime,
                confidence=0.0,
                candidates=(),
                reason="nenhum candidato recuperado ou verificado",
            )

        best = top3[0]
        margin = _compute_margin(top3)
        conf_thr, cand_thr, min_margin, min_count = self._regime_rules(eff_regime)

        if eff_regime == AudioRegime.LOW_SNR_NOISY:
            structure_ok = best.monotonic_matches >= min_count or best.distinct_time_regions >= 2
            structure_desc = (
                f"matches_ordenados={best.monotonic_matches}, "
                f"regiões={best.distinct_time_regions}"
            )
        else:
            structure_ok = best.distinct_time_regions >= min_count
            structure_desc = f"regiões={best.distinct_time_regions}/{min_count}"

        margin_ok = margin is not None and margin >= min_margin

        if best.total_score >= conf_thr and margin_ok and structure_ok:
            return IdentificationResult(
                opaque_id=report.opaque_id,
                status=IdentificationStatus.CONFIRMED,
                regime=eff_regime,
                confidence=round(min(1.0, best.total_score), 4),
                margin_ratio=margin,
                top_match=best,
                candidates=top3,
                reason=(
                    f"confirmado no regime {eff_regime.value}: "
                    f"score={best.total_score:.2f}>={conf_thr:.2f}, "
                    f"margem={margin:.2f}x>={min_margin:.2f}x, {structure_desc}"
                ),
            )

        if best.total_score >= cand_thr:
            reasons: list[str] = []
            if best.total_score < conf_thr:
                reasons.append(f"score {best.total_score:.2f} abaixo de {conf_thr:.2f}")
            if not margin_ok:
                reasons.append(f"margem {margin:.2f}x abaixo de {min_margin:.2f}x")
            if not structure_ok:
                reasons.append(f"cobertura insuficiente ({structure_desc})")
            return IdentificationResult(
                opaque_id=report.opaque_id,
                status=IdentificationStatus.CANDIDATES,
                regime=eff_regime,
                confidence=round(min(0.74, best.total_score * 0.9), 4),
                margin_ratio=margin,
                top_match=None,
                candidates=top3,
                reason="candidatos prováveis em zona de incerteza: " + "; ".join(reasons),
            )

        return IdentificationResult(
            opaque_id=report.opaque_id,
            status=IdentificationStatus.UNIDENTIFIED,
            regime=eff_regime,
            confidence=round(max(0.0, best.total_score * 0.5), 4),
            margin_ratio=margin,
            top_match=None,
            candidates=top3,
            reason=(
                f"abstenção: melhor candidato ({best.identity.artist} - {best.identity.track}) "
                f"obteve score {best.total_score:.2f}, abaixo do piso {cand_thr:.2f}"
            ),
        )
