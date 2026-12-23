"""Adapter plugável para a API oficial do Genius."""

from __future__ import annotations

import httpx

from music_identifier.domain.models import SearchHit, SearchQuery
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter
from music_identifier.lyric_search_engine.providers._base import ResilientHttpProviderBase


class GeniusProvider(ResilientHttpProviderBase):
    """Consulta o endpoint /search da API do Genius (requer Bearer token)."""

    provider_name: str = "genius"
    _ENDPOINT = "https://api.genius.com/search"

    def __init__(
        self,
        access_token: str,
        client: httpx.Client | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        super().__init__(
            client=client,
            cache=cache,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
        )
        self._access_token = access_token

    def search(self, query: SearchQuery, max_results: int = 5) -> list[SearchHit]:
        clean_q = query.text.replace('"', "").strip()
        cached = self._cache_get(clean_q)
        if isinstance(cached, list):
            return [SearchHit.model_validate(item) for item in cached[:max_results]]

        data = self._request_json(
            "GET",
            self._ENDPOINT,
            params={"q": clean_q},
            headers={"Authorization": f"Bearer {self._access_token}"},
        )
        self._circuit_breaker.record_success()

        raw_hits = data.get("response", {}).get("hits", [])
        hits: list[SearchHit] = []
        for idx, entry in enumerate(raw_hits[:max_results], start=1):
            if not isinstance(entry, dict):
                continue
            result = entry.get("result", {})
            if not isinstance(result, dict):
                continue
            url = str(result.get("url", ""))
            if not url:
                continue
            primary_artist = result.get("primary_artist", {})
            artist = (
                str(primary_artist.get("name", "")).strip() or None
                if isinstance(primary_artist, dict)
                else None
            )
            track = str(result.get("title", "")).strip() or None
            hits.append(
                SearchHit(
                    provider=self.provider_name,
                    url=url,
                    title=str(result.get("full_title", "") or f"{track or ''} - {artist or ''}"),
                    artist=artist,
                    track=track,
                    rank=idx,
                )
            )

        self._cache_set(clean_q, [hit.model_dump() for hit in hits])
        return hits
