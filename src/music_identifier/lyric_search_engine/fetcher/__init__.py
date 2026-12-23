"""Fetchers e normalizador de letras."""

from music_identifier.lyric_search_engine.fetcher.composite import CompositeLyricsFetcher
from music_identifier.lyric_search_engine.fetcher.genius_fetcher import (
    GeniusFetcher,
    parse_genius_html,
)
from music_identifier.lyric_search_engine.fetcher.letras_fetcher import (
    LetrasMusBrFetcher,
    parse_letras_html,
)
from music_identifier.lyric_search_engine.fetcher.normalizer import clean_lyrics_text
from music_identifier.lyric_search_engine.fetcher.vagalume_fetcher import (
    VagalumeFetcher,
    parse_vagalume_html,
)

__all__ = [
    "CompositeLyricsFetcher",
    "GeniusFetcher",
    "LetrasMusBrFetcher",
    "VagalumeFetcher",
    "clean_lyrics_text",
    "parse_genius_html",
    "parse_letras_html",
    "parse_vagalume_html",
]
