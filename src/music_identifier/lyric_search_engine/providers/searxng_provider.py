"""Provider de dorking via SearXNG local com cache, rate limit e circuit breaker."""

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


class SearXNGProvider(ResilientHttpProviderBase):
    """Executa dorking estruturado (ex.: site:letras.mus.br) via SearXNG local."""

    provider_name: str = "searxng"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8888",
        client: httpx.Client | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        cache_ttl_seconds: float = 86_400.0,
    ) -> None:
        super().__init__(
            client=client,
            cache=cache,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
            cache_ttl_seconds=cache_ttl_seconds,
        )
        self._search_url = f"{base_url.rstrip('/')}/search"

    def search(self, query: SearchQuery, max_results: int = 5) -> list[SearchHit]:
        formatted = format_dork_query(query)
        cached = self._cache_get(formatted)
        if isinstance(cached, list):
            return [SearchHit.model_validate(item) for item in cached[:max_results]]

        data = self._request_json(
            "GET",
            self._search_url,
            params={"q": formatted, "format": "json"},
        )

        results = data.get("results", [])
        unresponsive = data.get("unresponsive_engines", [])
        if not results and unresponsive:
            self._circuit_breaker.record_failure()
            raise RuntimeError(
                f"SearXNG sem resultados e com motores suspensos: {unresponsive}"
            )
        self._circuit_breaker.record_success()

        hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", ""))
            if not url or url in seen_urls:
                continue
            artist, track = parse_lyrics_url(url)
            if artist is None and track is None and query.site is not None:
                continue
            seen_urls.add(url)
            hits.append(
                SearchHit(
                    provider=self.provider_name,
                    url=url,
                    title=str(item.get("title", "")),
                    artist=artist,
                    track=track,
                    rank=len(hits) + 1,
                    snippet=str(item.get("content", "")),
                )
            )
            if len(hits) >= max_results:
                break

        self._cache_set(formatted, [hit.model_dump() for hit in hits])
        return hits
