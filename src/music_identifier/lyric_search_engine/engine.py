"""Fachada pública isolada do motor lyric_search_engine (ADR-005)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from music_identifier.domain.models import (
    ScoredCandidate,
    SearchHit,
    TranscriptBundle,
    VerificationReport,
)
from music_identifier.domain.policies import ThresholdConfig
from music_identifier.lyric_search_engine.federation import FusedCandidate, SearchFederation
from music_identifier.lyric_search_engine.fetcher.composite import CompositeLyricsFetcher
from music_identifier.lyric_search_engine.phonetic import LanguageProfileRegistry
from music_identifier.lyric_search_engine.query_planner import QueryPlanner
from music_identifier.lyric_search_engine.verifier import DeepLyricVerifier


class LyricSearchEngine:
    """Motor independente: TranscriptBundle -> ondas de busca -> RRF -> verificação profunda."""

    def __init__(
        self,
        federation: SearchFederation,
        fetcher: CompositeLyricsFetcher,
        planner: QueryPlanner | None = None,
        verifier: DeepLyricVerifier | None = None,
        profile_registry: LanguageProfileRegistry | None = None,
        thresholds: ThresholdConfig | None = None,
        sites: Sequence[str] = ("letras.mus.br", "vagalume.com.br", "genius.com"),
        wave1_budget: int = 6,
        wave2_budget: int = 6,
        top_k_verify: int = 12,
        should_stop_early: Callable[[Sequence[ScoredCandidate]], bool] | None = None,
    ) -> None:
        self._federation = federation
        self._fetcher = fetcher
        self._planner = planner or QueryPlanner()
        self._verifier = verifier or DeepLyricVerifier()
        self._profiles = profile_registry or LanguageProfileRegistry()
        self._thresholds = thresholds or ThresholdConfig()
        self._sites = tuple(sites)
        self._wave1_budget = wave1_budget
        self._wave2_budget = wave2_budget
        self._top_k_verify = top_k_verify
        self._should_stop_early = should_stop_early

    def _pick_best_hit(self, candidate: FusedCandidate) -> SearchHit | None:
        if not candidate.hits:
            return None
        return min(candidate.hits, key=lambda h: h.rank)

    def _verify_pool(
        self,
        bundle: TranscriptBundle,
        pool: dict[str, FusedCandidate],
        already_scored: dict[str, ScoredCandidate],
        profile_sample: str,
    ) -> list[ScoredCandidate]:
        profile = self._profiles.get(bundle.language, sample_text=profile_sample)
        for key, candidate in pool.items():
            if key in already_scored:
                continue
            best_hit = self._pick_best_hit(candidate)
            if best_hit is None:
                continue
            doc = self._fetcher.fetch(best_hit, canonical_key=key, profile=profile)
            if doc is None:
                continue
            already_scored[key] = self._verifier.verify(
                bundle=bundle,
                candidate=candidate,
                doc=doc,
                profile=profile,
                region_gap_seconds=self._thresholds.region_gap_seconds,
                min_distinctiveness_idf=self._thresholds.min_distinctiveness_idf,
            )
        ranked = sorted(already_scored.values(), key=lambda c: -c.total_score)
        return ranked

    def identify_from_transcript(self, bundle: TranscriptBundle) -> VerificationReport:
        """Executa planejamento em ondas, fusão RRF e verificação profunda da letra completa."""
        sample_text = " ".join(seg.text for seg in bundle.segments[:10])
        profile = self._profiles.get(bundle.language, sample_text=sample_text)
        windows = self._planner.extract_windows(bundle, profile)
        if not windows:
            return VerificationReport(opaque_id=bundle.opaque_id)

        already_queried: set[str] = set()
        pool: dict[str, FusedCandidate] = {}
        scored: dict[str, ScoredCandidate] = {}
        providers_used: set[str] = set()
        providers_degraded: set[str] = set()
        total_queries = 0

        # Onda 1 (econômica, com early stopping)
        wave1 = self._planner.plan_wave(
            windows,
            wave=1,
            sites=self._sites[:1] or ("letras.mus.br",),
            budget=self._wave1_budget,
            already_queried=frozenset(already_queried),
        )
        for q in wave1:
            already_queried.add(f"{q.site}::{q.text}")

        batch1 = self._federation.execute_batch(wave1, top_k=self._top_k_verify)
        total_queries += batch1.queries_executed
        providers_used.update(batch1.providers_used)
        providers_degraded.update(batch1.providers_degraded)
        for cand in batch1.fused_candidates:
            pool[cand.identity.canonical_key] = cand

        ranked = self._verify_pool(bundle, pool, scored, sample_text)
        if self._should_stop_early is not None and self._should_stop_early(ranked):
            return VerificationReport(
                opaque_id=bundle.opaque_id,
                queries_executed=total_queries,
                candidates=tuple(ranked),
                providers_used=tuple(sorted(providers_used)),
                providers_degraded=tuple(sorted(providers_degraded)),
                stopped_early=True,
            )

        # Onda 2 (expansão relaxada + sites secundários)
        wave2 = self._planner.plan_wave(
            windows,
            wave=2,
            sites=self._sites,
            budget=self._wave2_budget,
            already_queried=frozenset(already_queried),
        )
        if wave2:
            batch2 = self._federation.execute_batch(wave2, top_k=self._top_k_verify)
            total_queries += batch2.queries_executed
            providers_used.update(batch2.providers_used)
            providers_degraded.update(batch2.providers_degraded)
            for cand in batch2.fused_candidates:
                key = cand.identity.canonical_key
                existing = pool.get(key)
                if existing is None or cand.rrf_score > existing.rrf_score:
                    pool[key] = cand
            ranked = self._verify_pool(bundle, pool, scored, sample_text)

        return VerificationReport(
            opaque_id=bundle.opaque_id,
            queries_executed=total_queries,
            candidates=tuple(ranked),
            providers_used=tuple(sorted(providers_used)),
            providers_degraded=tuple(sorted(providers_degraded)),
            stopped_early=False,
        )
