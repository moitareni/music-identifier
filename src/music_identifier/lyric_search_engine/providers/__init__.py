"""Provedores de busca do lyric_search_engine."""

from music_identifier.lyric_search_engine.providers.brave_provider import BraveSearchProvider
from music_identifier.lyric_search_engine.providers.genius_provider import GeniusProvider
from music_identifier.lyric_search_engine.providers.local_index_provider import LocalLyricIndex
from music_identifier.lyric_search_engine.providers.searxng_provider import SearXNGProvider
from music_identifier.lyric_search_engine.providers.serper_provider import SerperProvider
from music_identifier.lyric_search_engine.providers.vagalume_provider import VagalumeProvider

__all__ = [
    "BraveSearchProvider",
    "GeniusProvider",
    "LocalLyricIndex",
    "SearXNGProvider",
    "SerperProvider",
    "VagalumeProvider",
]
