"""Executor do Fast Path acústico: fingerprint bruto + fallback CASS (BandIt)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from music_identifier.domain.models import (
    AlignedEvidence,
    AudioInput,
    AudioTriage,
    ScoredCandidate,
    Stem,
)
from music_identifier.domain.ports import AudioSeparator, Fingerprinter
from music_identifier.infra.rate_limit import CircuitOpenError

logger = logging.getLogger("music_identifier.fingerprint")


class FastPathOutcome(BaseModel):
    """Resultado consolidado do estágio Fast Path acústico."""

    model_config = ConfigDict(frozen=True)

    candidates: tuple[ScoredCandidate, ...] = ()
    used_cass: bool = False
    providers_used: tuple[str, ...] = ()
    providers_degraded: tuple[str, ...] = ()


def _merge_candidates(batches: Sequence[Sequence[ScoredCandidate]]) -> tuple[ScoredCandidate, ...]:
    merged: dict[str, ScoredCandidate] = {}
    for batch in batches:
        for cand in batch:
            key = cand.identity.canonical_key
            prev = merged.get(key)
            if prev is None:
                merged[key] = cand
                continue

            providers = tuple(sorted(set(prev.providers) | set(cand.providers)))
            urls = tuple(sorted(set(prev.urls) | set(cand.urls)))
            evidences: list[AlignedEvidence] = list(prev.evidences) + list(cand.evidences)
            boost = 0.12 if len(providers) > len(prev.providers) else 0.06
            combined_score = min(1.0, max(prev.total_score, cand.total_score) + boost)
            merged[key] = ScoredCandidate(
                identity=prev.identity,
                total_score=round(combined_score, 4),
                corroboration_score=round(min(1.0, max(prev.corroboration_score, 0.7)), 4),
                distinct_time_regions=max(prev.distinct_time_regions, cand.distinct_time_regions),
                providers=providers,
                evidences=tuple(evidences[:10]),
                urls=urls,
            )

    ranked = sorted(merged.values(), key=lambda c: -c.total_score)
    return tuple(ranked)


class FastPathRunner:
    """Executa fingerprinters no áudio bruto e, se necessário, no stem de música do BandIt."""

    def __init__(
        self,
        fingerprinters: Sequence[Fingerprinter],
        cass_separator: AudioSeparator | None = None,
        strong_threshold: float = 0.78,
    ) -> None:
        self._fingerprinters = list(fingerprinters)
        self._cass_separator = cass_separator
        self._strong_threshold = strong_threshold

    def _run_providers(
        self,
        audio_path: str,
        used: set[str],
        degraded: set[str],
    ) -> list[list[ScoredCandidate]]:
        batches: list[list[ScoredCandidate]] = []
        for fp in self._fingerprinters:
            try:
                result = list(fp.identify(audio_path))
                used.add(fp.provider_name)
                if result:
                    batches.append(result)
            except CircuitOpenError as exc:
                degraded.add(fp.provider_name)
                logger.warning("Fingerprinter degradado (circuit open): %s", exc)
            except Exception as exc:
                degraded.add(fp.provider_name)
                logger.warning("Erro no fingerprinter '%s': %s", fp.provider_name, exc)
        return batches

    def _pick_music_stem(self, stems: Sequence[Stem]) -> Stem | None:
        for stem in stems:
            if stem.kind == "music":
                return stem
        return stems[0] if stems else None

    def run(
        self,
        audio: AudioInput,
        triage: AudioTriage,
        output_dir: str,
        *,
        force_cass: bool = False,
    ) -> FastPathOutcome:
        if not self._fingerprinters:
            return FastPathOutcome()

        used: set[str] = set()
        degraded: set[str] = set()

        batches = self._run_providers(audio.audio_path, used, degraded)
        candidates = _merge_candidates(batches)

        best_score = candidates[0].total_score if candidates else 0.0
        should_cass = (
            best_score < self._strong_threshold
            and (triage.should_run_cass or force_cass)
            and self._cass_separator is not None
        )

        used_cass = False
        if should_cass and self._cass_separator is not None:
            try:
                stems = self._cass_separator.separate(audio, output_dir)
                music_stem = self._pick_music_stem(stems)
                if music_stem is not None:
                    used_cass = True
                    cass_batches = self._run_providers(music_stem.path, used, degraded)
                    candidates = _merge_candidates([*batches, *cass_batches])
            except Exception as exc:
                degraded.add(self._cass_separator.name)
                logger.warning("Falha na separação CASS '%s': %s", self._cass_separator.name, exc)

        return FastPathOutcome(
            candidates=candidates,
            used_cass=used_cass,
            providers_used=tuple(sorted(used)),
            providers_degraded=tuple(sorted(degraded)),
        )
