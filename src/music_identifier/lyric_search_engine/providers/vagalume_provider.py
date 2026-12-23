"""Adapter plugável para a API gratuita do Vagalume (busca por trecho de letra)."""

from __future__ import annotations

import httpx

from music_identifier.domain.models import SearchHit, SearchQuery
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter
from music_identifier.lyric_search_engine.providers._base import ResilientHttpProviderBase


class VagalumeProvider(ResilientHttpProviderBase):
    """Consulta o endpoint público search.excerpt da API Vagalume."""

    provider_name: str = "vagalume"
    _ENDPOINT = "https://api.vagalume.com.br/search.excerpt"

    def __init__(
        self,
        api_key: str | None = None,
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
        clean_q = query.text.replace('"', "").strip()
        cached = self._cache_get(clean_q)
        if isinstance(cached, list):
            return [SearchHit.model_validate(item) for item in cached[:max_results]]

        params: dict[str, object] = {"q": clean_q, "limit": max_results}
        if self._api_key:
            params["apikey"] = self._api_key

        data = self._request_json("GET", self._ENDPOINT, params=params)
        self._circuit_breaker.record_success()

        docs = data.get("response", {}).get("docs", [])
        hits: list[SearchHit] = []
        for idx, doc in enumerate(docs[:max_results], start=1):
            if not isinstance(doc, dict):
                continue
            raw_url = str(doc.get("url", ""))
            url = (
                raw_url
                if raw_url.startswith("http")
                else f"https://www.vagalume.com.br{raw_url}"
            )
            artist = str(doc.get("band", "")).strip() or None
            track = str(doc.get("title", "")).strip() or None
            hits.append(
                SearchHit(
                    provider=self.provider_name,
                    url=url,
                    title=f"{track or ''} - {artist or ''}".strip(" -"),
                    artist=artist,
                    track=track,
                    rank=idx,
                )
            )

        self._cache_set(clean_q, [hit.model_dump() for hit in hits])
        return hits
