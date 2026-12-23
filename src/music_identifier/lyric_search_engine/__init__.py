"""Motor independente de busca e verificação profunda de letras (ADR-005)."""

from music_identifier.lyric_search_engine.engine import LyricSearchEngine
from music_identifier.lyric_search_engine.federation import (
    FederationBatchResult,
    FusedCandidate,
    SearchFederation,
    extract_identity_from_hit,
)
from music_identifier.lyric_search_engine.fetcher import (
    CompositeLyricsFetcher,
    GeniusFetcher,
    LetrasMusBrFetcher,
    VagalumeFetcher,
    clean_lyrics_text,
)
from music_identifier.lyric_search_engine.phonetic import (
    ENProfile,
    LanguageProfileRegistry,
    LocalAlignmentResult,
    PTBRProfile,
    metaphone_en,
    metaphone_ptbr,
    smith_waterman_phonetic,
)
from music_identifier.lyric_search_engine.providers import (
    BraveSearchProvider,
    GeniusProvider,
    LocalLyricIndex,
    SearXNGProvider,
    SerperProvider,
    VagalumeProvider,
)
from music_identifier.lyric_search_engine.query_planner import QueryPlanner
from music_identifier.lyric_search_engine.verifier import DeepLyricVerifier

__all__ = [
    "BraveSearchProvider",
    "CompositeLyricsFetcher",
    "DeepLyricVerifier",
    "ENProfile",
    "FederationBatchResult",
    "FusedCandidate",
    "GeniusFetcher",
    "GeniusProvider",
    "LanguageProfileRegistry",
    "LetrasMusBrFetcher",
    "LocalAlignmentResult",
    "LocalLyricIndex",
    "LyricSearchEngine",
    "PTBRProfile",
    "QueryPlanner",
    "SearXNGProvider",
    "SearchFederation",
    "SerperProvider",
    "VagalumeFetcher",
    "VagalumeProvider",
    "clean_lyrics_text",
    "extract_identity_from_hit",
    "metaphone_en",
    "metaphone_ptbr",
    "smith_waterman_phonetic",
]
