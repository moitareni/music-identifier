"""Parser e fetcher para páginas de letras do letras.mus.br."""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from music_identifier.domain.models import LyricDocument, SearchHit, TrackIdentity
from music_identifier.lyric_search_engine.fetcher.normalizer import clean_lyrics_text
from music_identifier.lyric_search_engine.providers._base import parse_lyrics_url


def parse_letras_html(html: str, hit: SearchHit) -> LyricDocument | None:
    """Extrai LyricDocument do HTML do letras.mus.br."""
    soup = BeautifulSoup(html, "html.parser")
    container = (
        soup.select_one(".lyric-original")
        or soup.select_one(".cnt-letra")
        or soup.select_one("article")
    )
    if container is None:
        return None
    for br in container.find_all("br"):
        br.replace_with("\n")
    raw_text = container.get_text("\n")
    cleaned = clean_lyrics_text(raw_text)
    if not cleaned:
        return None

    url_artist, url_track = parse_lyrics_url(hit.url)
    artist = hit.artist or url_artist or "Desconhecido"
    track = hit.track or url_track or hit.title
    return LyricDocument(
        identity=TrackIdentity(artist=artist, track=track),
        source="letras.mus.br",
        url=hit.url,
        raw_lyrics="\n".join(cleaned),
        cleaned_lines=cleaned,
    )


class LetrasMusBrFetcher:
    """Fetcher HTTP para letras.mus.br (usa html.parser da stdlib)."""

    source_name: str = "letras.mus.br"

    def __init__(self, client: httpx.Client | None = None, timeout_seconds: float = 20.0) -> None:
        self._client = client if client is not None else httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "MusicIdentifier/0.1 (+https://github.com/local/music-id)"},
        )
        self._owns_client = client is None

    def supports(self, url: str) -> bool:
        return "letras.mus.br/" in url.lower()

    def fetch(self, hit: SearchHit) -> LyricDocument | None:
        response = self._client.get(hit.url)
        response.raise_for_status()
        return parse_letras_html(response.text, hit)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
