"""Adapter plugável opcional para Brave Search API."""

from __future__ import annotations

import httpx

from music_identifier.domain.models import SearchHit, SearchQuery
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter
from music_identifier.lyric_search_engine.providers._base import (
    ResilientHttpProviderBase,
    format_dork_query,
    parse_lyrics_url,
)


class BraveSearchProvider(ResilientHttpProviderBase):
    """Adapter opcional para Brave Search API (desabilitado por padrão, ADR-002)."""

    provider_name: str = "brave"
    _ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def __init__(
        self,
        api_key: str,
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
        self._api_key = api_key

    def search(self, query: SearchQuery, max_results: int = 5) -> list[SearchHit]:
        formatted = format_dork_query(query)
        cached = self._cache_get(formatted)
        if isinstance(cached, list):
            return [SearchHit.model_validate(item) for item in cached[:max_results]]

        data = self._request_json(
            "GET",
            self._ENDPOINT,
            params={"q": formatted, "count": max_results},
            headers={"X-Subscription-Token": self._api_key, "Accept": "application/json"},
        )
        self._circuit_breaker.record_success()

        results = data.get("web", {}).get("results", [])
        hits: list[SearchHit] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", ""))
            if not url:
                continue
            artist, track = parse_lyrics_url(url)
            if artist is None and track is None and query.site is not None:
                continue
            hits.append(
                SearchHit(
                    provider=self.provider_name,
                    url=url,
                    title=str(item.get("title", "")),
                    artist=artist,
                    track=track,
                    rank=len(hits) + 1,
                    snippet=str(item.get("description", "")),
                )
            )
            if len(hits) >= max_results:
                break

        self._cache_set(formatted, [hit.model_dump() for hit in hits])
        return hits
