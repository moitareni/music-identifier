"""Testes unitários dos fetchers e normalização de letras."""

from __future__ import annotations

import httpx

from music_identifier.domain.models import SearchHit
from music_identifier.infra.cache import SQLiteCache
from music_identifier.lyric_search_engine.fetcher import (
    CompositeLyricsFetcher,
    LetrasMusBrFetcher,
    clean_lyrics_text,
    parse_genius_html,
    parse_letras_html,
    parse_vagalume_html,
)
from music_identifier.lyric_search_engine.phonetic import PTBRProfile
from music_identifier.lyric_search_engine.providers import LocalLyricIndex


def test_clean_lyrics_text_strips_tags_and_credits() -> None:
    raw = """
    [Refrão]
    Prefiro arriscar do que nunca sentir (2x)
    Composição: Bullet Bane

    [Verso 1]
    Eu quero sentir
    """
    assert clean_lyrics_text(raw) == (
        "Prefiro arriscar do que nunca sentir",
        "Eu quero sentir",
    )


def test_html_parsers_for_all_sources() -> None:
    letras_html = (
        '<div class="lyric-original"><p>Linha um<br>Linha dois</p>'
        "<p>[Refrão]<br>Eu quero sentir</p></div>"
    )
    doc_l = parse_letras_html(
        letras_html,
        SearchHit(
            provider="searxng",
            url="https://www.letras.mus.br/bullet-bane/sentir/",
            title="Sentir - Bullet Bane",
            rank=1,
        ),
    )
    assert doc_l is not None
    assert doc_l.identity.canonical_key == "bullet bane::sentir"
    assert doc_l.cleaned_lines == ("Linha um", "Linha dois", "Eu quero sentir")

    vag_html = '<div id="lyrics">Primeira linha<br/>Segunda linha</div>'
    doc_v = parse_vagalume_html(
        vag_html,
        SearchHit(
            provider="vagalume",
            url="https://www.vagalume.com.br/bullet-bane/sentir.html",
            title="Sentir - Bullet Bane",
            rank=1,
        ),
    )
    assert doc_v is not None and len(doc_v.cleaned_lines) == 2

    gen_html = '<div data-lyrics-container="true">[Verse]<br>Hello world<br>Feel alive</div>'
    doc_g = parse_genius_html(
        gen_html,
        SearchHit(
            provider="genius",
            url="https://genius.com/Artist-song-lyrics",
            title="Song - Artist",
            rank=1,
        ),
    )
    assert doc_g is not None and doc_g.cleaned_lines == ("Hello world", "Feel alive")


def test_composite_fetcher_caches_and_indexes() -> None:
    calls = [0]

    def handler(_: httpx.Request) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(
            200,
            text='<div class="lyric-original">Prefiro arriscar<br>do que nunca sentir</div>',
        )

    hit = SearchHit(
        provider="searxng",
        url="https://www.letras.mus.br/bullet-bane/sentir/",
        title="Sentir - Bullet Bane",
        artist="Bullet Bane",
        track="Sentir",
        rank=1,
    )
    profile = PTBRProfile()
    with (
        SQLiteCache(":memory:") as cache,
        LocalLyricIndex(":memory:") as idx,
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        composite = CompositeLyricsFetcher(
            fetchers=[LetrasMusBrFetcher(client=client)],
            cache=cache,
            local_index=idx,
        )
        doc1 = composite.fetch(hit, canonical_key="bullet bane::sentir", profile=profile)
        doc2 = composite.fetch(hit, canonical_key="bullet bane::sentir", profile=profile)
        assert doc1 is not None and doc2 is not None
        assert calls[0] == 1
        assert idx.count() == 1
