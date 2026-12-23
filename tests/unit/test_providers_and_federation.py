"""Testes offline de providers (MockTransport), LocalLyricIndex FTS5 e SearchFederation RRF."""

from __future__ import annotations

import contextlib

import httpx

from music_identifier.domain.models import LyricDocument, SearchQuery, TrackIdentity
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker
from music_identifier.lyric_search_engine.federation import SearchFederation
from music_identifier.lyric_search_engine.phonetic import PTBRProfile
from music_identifier.lyric_search_engine.providers import (
    BraveSearchProvider,
    GeniusProvider,
    LocalLyricIndex,
    SearXNGProvider,
    SerperProvider,
    VagalumeProvider,
)


def test_local_lyric_index_fts5_lexical_and_phonetic() -> None:
    profile = PTBRProfile()
    with LocalLyricIndex(":memory:") as idx:
        doc = LyricDocument(
            identity=TrackIdentity(artist="Bullet Bane", track="Sentir"),
            source="local",
            url="https://www.letras.mus.br/bullet-bane/sentir/",
            raw_lyrics="Prefiro arriscar do que nunca sentir\nCoração sentir",
            cleaned_lines=("Prefiro arriscar do que nunca sentir", "Coração sentir"),
        )
        idx.index_document(doc, profile)
        assert idx.count() == 1

        hits = idx.search(SearchQuery(text="prefiro arriscar"), profile=profile)
        assert len(hits) == 1
        assert hits[0].artist == "Bullet Bane"

        # Busca com variação fonética
        phon_hits = idx.search(SearchQuery(text="koracao sentyr"), profile=profile)
        assert len(phon_hits) == 1


def test_searxng_provider_and_circuit_breaker_on_429() -> None:
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://www.letras.mus.br/bullet-bane/sentir/traducao.html",
                            "title": "Tradução",
                        },
                        {
                            "url": "https://www.letras.mus.br/bullet-bane/sentir/",
                            "title": "Sentir - Bullet Bane",
                        },
                    ]
                },
            )
        return httpx.Response(429, text="Too Many Requests")

    cb = CircuitBreaker("searxng", failure_threshold=1, recovery_timeout_seconds=60.0)
    with SQLiteCache(":memory:") as cache, httpx.Client(
        transport=httpx.MockTransport(handler)
    ) as client:
        provider = SearXNGProvider(client=client, cache=cache, circuit_breaker=cb)
        hits = provider.search(SearchQuery(text='"prefiro arriscar"', site="letras.mus.br"))
        assert len(hits) == 1
        assert hits[0].artist == "Bullet Bane"
        assert hits[0].track == "Sentir"

        # Segunda chamada idêntica vem do cache
        hits_cached = provider.search(SearchQuery(text='"prefiro arriscar"', site="letras.mus.br"))
        assert len(hits_cached) == 1
        assert calls[0] == 1

        # Terceira consulta nova leva 429 e abre o circuit breaker
        with contextlib.suppress(httpx.HTTPStatusError):
            provider.search(SearchQuery(text='"outra frase"', site="letras.mus.br"))
        assert not cb.allow_request()


def test_optional_api_providers_and_rrf_federation() -> None:
    def vagalume_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "response": {
                    "docs": [
                        {
                            "band": "Bullet Bane",
                            "title": "Sentir",
                            "url": "/bullet-bane/sentir.html",
                        }
                    ]
                }
            },
        )

    def genius_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "response": {
                    "hits": [
                        {
                            "result": {
                                "url": "https://genius.com/Bullet-bane-sentir-lyrics",
                                "title": "Sentir",
                                "full_title": "Sentir by Bullet Bane",
                                "primary_artist": {"name": "Bullet Bane"},
                            }
                        }
                    ]
                }
            },
        )

    def serper_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "link": "https://www.letras.mus.br/bullet-bane/sentir/",
                        "title": "Sentir - Bullet Bane",
                        "snippet": "prefiro arriscar",
                    }
                ]
            },
        )

    def brave_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "url": "https://www.letras.mus.br/bullet-bane/cura/",
                            "title": "Cura - Bullet Bane",
                            "description": "cura",
                        }
                    ]
                }
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(vagalume_handler)) as c_vag,
        httpx.Client(transport=httpx.MockTransport(genius_handler)) as c_gen,
        httpx.Client(transport=httpx.MockTransport(serper_handler)) as c_ser,
        httpx.Client(transport=httpx.MockTransport(brave_handler)) as c_brv,
    ):
        fed = SearchFederation(
            providers=[
                VagalumeProvider(client=c_vag),
                GeniusProvider(access_token="tok", client=c_gen),
                SerperProvider(api_key="key", client=c_ser),
                BraveSearchProvider(api_key="key", client=c_brv),
            ]
        )
        batch = fed.execute_batch([SearchQuery(text="prefiro arriscar", site="letras.mus.br")])
        assert batch.queries_executed == 1
        assert len(batch.providers_used) == 4
        assert batch.fused_candidates[0].identity.canonical_key == "bullet bane::sentir"
        assert len(batch.fused_candidates[0].providers) == 3
