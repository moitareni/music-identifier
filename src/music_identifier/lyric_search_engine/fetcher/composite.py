"""Fetcher composto com cache SQLite e indexação incremental no LocalLyricIndex."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from music_identifier.domain.models import LyricDocument, SearchHit
from music_identifier.domain.ports import LanguageProfile, LyricsFetcher
from music_identifier.infra.cache import SQLiteCache
from music_identifier.lyric_search_engine.providers.local_index_provider import LocalLyricIndex

logger = logging.getLogger("music_identifier.fetcher")


class CompositeLyricsFetcher:
    """Consulta índice local e cache antes de buscar via fetchers HTTP específicos."""

    def __init__(
        self,
        fetchers: Sequence[LyricsFetcher] = (),
        cache: SQLiteCache | None = None,
        local_index: LocalLyricIndex | None = None,
        cache_ttl_seconds: float = 7 * 86_400.0,
    ) -> None:
        self._fetchers = list(fetchers)
        self._cache = cache
        self._local_index = local_index
        self._cache_ttl = cache_ttl_seconds

    def fetch(
        self,
        hit: SearchHit,
        canonical_key: str | None = None,
        profile: LanguageProfile | None = None,
    ) -> LyricDocument | None:
        if self._local_index is not None and canonical_key:
            indexed = self._local_index.get_document(canonical_key)
            if indexed is not None:
                return indexed

        if self._cache is not None:
            cached = self._cache.get("lyrics", hit.url)
            if isinstance(cached, dict):
                doc = LyricDocument.model_validate(cached)
                if self._local_index is not None and profile is not None:
                    self._local_index.index_document(doc, profile)
                return doc

        for fetcher in self._fetchers:
            if not fetcher.supports(hit.url):
                continue
            try:
                fetched_doc = fetcher.fetch(hit)
            except Exception as exc:
                logger.warning(
                    "Falha no fetcher '%s' para %s: %s",
                    fetcher.source_name,
                    hit.url,
                    exc,
                )
                continue
            if fetched_doc is None:
                continue
            if self._cache is not None:
                self._cache.set(
                    "lyrics",
                    hit.url,
                    fetched_doc.model_dump(),
                    ttl_seconds=self._cache_ttl,
                )
            if self._local_index is not None and profile is not None:
                self._local_index.index_document(fetched_doc, profile)
            return fetched_doc

        return None
