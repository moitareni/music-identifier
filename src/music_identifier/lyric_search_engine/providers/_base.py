"""Helpers compartilhados para providers HTTP resilientes e parsing de URLs."""

from __future__ import annotations

import re
from typing import Any

import httpx

from music_identifier.domain.models import SearchQuery
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter

_LETRAS_RE = re.compile(r"^https?://(?:www\.)?letras\.mus\.br/([^/]+)/([^/]+)/?$")
_VAGALUME_RE = re.compile(r"^https?://(?:www\.)?vagalume\.com\.br/([^/]+)/([^/]+)\.html?$")
_GENIUS_RE = re.compile(r"^https?://(?:www\.)?genius\.com/([^/]+)-lyrics/?$")

_EXCLUDED_LETRAS_SLUGS = frozenset(
    ("traducao", "significado", "fotos", "discografia", "biografia", "cifra")
)


def format_dork_query(query: SearchQuery) -> str:
    """Formata a query incluindo operador site: quando definido."""
    if query.site and f"site:{query.site}" not in query.text:
        return f"{query.text} site:{query.site}"
    return query.text


def _slug_to_title(slug: str) -> str:
    return slug.replace("-", " ").replace("_", " ").strip().title()


def parse_lyrics_url(url: str) -> tuple[str | None, str | None]:
    """Extrai (artist, track) de URLs suportadas ou (None, None) se não for página de letra."""
    match_letras = _LETRAS_RE.match(url.split("?", 1)[0])
    if match_letras:
        artist_slug, track_slug = match_letras.group(1), match_letras.group(2)
        if track_slug.lower() in _EXCLUDED_LETRAS_SLUGS:
            return None, None
        return _slug_to_title(artist_slug), _slug_to_title(track_slug)

    match_vagalume = _VAGALUME_RE.match(url.split("?", 1)[0])
    if match_vagalume:
        return _slug_to_title(match_vagalume.group(1)), _slug_to_title(match_vagalume.group(2))

    match_genius = _GENIUS_RE.match(url.split("?", 1)[0])
    if match_genius:
        parts = match_genius.group(1).split("-", 1)
        if len(parts) == 2:
            return _slug_to_title(parts[0]), _slug_to_title(parts[1])
        return None, _slug_to_title(parts[0])

    return None, None


class ResilientHttpProviderBase:
    """Base enxuta com Cache SQLite, TokenBucketRateLimiter e CircuitBreaker."""

    provider_name: str = "http"

    def __init__(
        self,
        client: httpx.Client | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        cache_ttl_seconds: float = 86_400.0,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._client = client if client is not None else httpx.Client(timeout=timeout_seconds)
        self._owns_client = client is None
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            name=self.provider_name,
            failure_threshold=3,
            recovery_timeout_seconds=60.0,
        )
        self._cache_ttl = cache_ttl_seconds

    def _cache_get(self, key: str) -> Any | None:
        if self._cache is None:
            return None
        return self._cache.get(f"serp:{self.provider_name}", key)

    def _cache_set(self, key: str, value: Any) -> None:
        if self._cache is not None:
            self._cache.set(f"serp:{self.provider_name}", key, value, ttl_seconds=self._cache_ttl)

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._circuit_breaker.before_call()
        if self._rate_limiter is not None:
            self._rate_limiter.acquire()
        try:
            response = self._client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
            )
            if response.status_code in {403, 429, 503}:
                self._circuit_breaker.record_failure()
                response.raise_for_status()
            response.raise_for_status()
            data = response.json()
        except Exception:
            self._circuit_breaker.record_failure()
            raise
        if not isinstance(data, dict):
            self._circuit_breaker.record_failure()
            raise ValueError(f"Resposta JSON inesperada de {self.provider_name}")
        return data

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
