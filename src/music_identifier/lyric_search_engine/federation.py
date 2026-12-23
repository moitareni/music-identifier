"""Federação multi-fonte com fusão Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from music_identifier.domain.models import SearchHit, SearchQuery, TrackIdentity
from music_identifier.domain.ports import SearchProvider
from music_identifier.infra.rate_limit import CircuitOpenError
from music_identifier.lyric_search_engine.providers._base import parse_lyrics_url

logger = logging.getLogger("music_identifier.search")


def extract_identity_from_hit(hit: SearchHit) -> TrackIdentity | None:
    """Resolve TrackIdentity canônica a partir dos metadados, URL ou título do hit."""
    if hit.artist and hit.track:
        return TrackIdentity(artist=hit.artist, track=hit.track)

    url_artist, url_track = parse_lyrics_url(hit.url)
    if url_artist and url_track:
        return TrackIdentity(artist=url_artist, track=url_track)

    cleaned_title = hit.title.split("|", 1)[0].strip()
    if " - " in cleaned_title:
        left, right = cleaned_title.split(" - ", 1)
        if left.strip() and right.strip():
            return TrackIdentity(artist=right.strip(), track=left.strip())
    return None


@dataclass(frozen=True)
class FusedCandidate:
    """Candidato unificado após fusão RRF entre consultas e provedores."""

    identity: TrackIdentity
    rrf_score: float
    hits: tuple[SearchHit, ...]
    urls: tuple[str, ...]
    providers: tuple[str, ...]
    query_matches: int


@dataclass(frozen=True)
class FederationBatchResult:
    """Resultado consolidado da execução de um lote de consultas."""

    fused_candidates: tuple[FusedCandidate, ...]
    queries_executed: int
    providers_used: tuple[str, ...]
    providers_degraded: tuple[str, ...]


class SearchFederation:
    """Executa consultas em múltiplos providers e funde os resultados via RRF."""

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        provider_weights: Mapping[str, float] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._providers = list(providers)
        self._weights = dict(provider_weights or {})
        self._rrf_k = rrf_k

    def execute_batch(
        self,
        queries: Sequence[SearchQuery],
        max_results_per_query: int = 5,
        top_k: int = 12,
    ) -> FederationBatchResult:
        """Executa o lote de queries e retorna candidatos ordenados por score RRF."""
        scores: dict[str, float] = defaultdict(float)
        identities: dict[str, TrackIdentity] = {}
        hits_by_key: dict[str, list[SearchHit]] = defaultdict(list)
        urls_by_key: dict[str, set[str]] = defaultdict(set)
        providers_by_key: dict[str, set[str]] = defaultdict(set)
        query_matches: dict[str, set[tuple[str, str]]] = defaultdict(set)

        providers_used: set[str] = set()
        providers_degraded: set[str] = set()
        queries_executed = 0

        for query in queries:
            queries_executed += 1
            for provider in self._providers:
                name = provider.provider_name
                weight = self._weights.get(name, 1.0)
                if query.paired:
                    weight *= 1.35
                try:
                    hits = provider.search(query, max_results=max_results_per_query)
                except CircuitOpenError as exc:
                    providers_degraded.add(name)
                    logger.warning("Provider degradado (circuit open): %s", exc)
                    continue
                except Exception as exc:
                    providers_degraded.add(name)
                    logger.warning("Erro ao consultar provider '%s': %s", name, exc)
                    continue

                providers_used.add(name)
                for hit in hits:
                    identity = extract_identity_from_hit(hit)
                    if identity is None:
                        continue
                    key = identity.canonical_key
                    identities.setdefault(key, identity)
                    scores[key] += weight / (self._rrf_k + hit.rank)
                    hits_by_key[key].append(hit)
                    urls_by_key[key].add(hit.url)
                    providers_by_key[key].add(name)
                    query_matches[key].add((name, query.text))

        ordered_keys = sorted(scores, key=lambda k: -scores[k])[:top_k]
        fused = tuple(
            FusedCandidate(
                identity=identities[key],
                rrf_score=round(scores[key], 6),
                hits=tuple(hits_by_key[key]),
                urls=tuple(sorted(urls_by_key[key])),
                providers=tuple(sorted(providers_by_key[key])),
                query_matches=len(query_matches[key]),
            )
            for key in ordered_keys
        )
        return FederationBatchResult(
            fused_candidates=fused,
            queries_executed=queries_executed,
            providers_used=tuple(sorted(providers_used)),
            providers_degraded=tuple(sorted(providers_degraded)),
        )
