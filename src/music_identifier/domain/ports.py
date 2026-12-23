"""Contratos (Protocols) da Arquitetura Hexagonal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from music_identifier.domain.models import (
    AudioInput,
    IdentificationResult,
    LyricDocument,
    ScoredCandidate,
    SearchHit,
    SearchQuery,
    Stem,
    TranscriptBundle,
    TranscriptSegment,
    VerificationReport,
)
from music_identifier.domain.policies import AudioRegime, LanguageCode


@runtime_checkable
class AudioSeparator(Protocol):
    """Separa um áudio em um ou mais stems (vocals, music, speech, other)."""

    name: str

    def separate(self, audio: AudioInput, output_dir: str) -> Sequence[Stem]: ...


@runtime_checkable
class Transcriber(Protocol):
    """Transcreve um stem vocal em segmentos (preferencialmente com word_timestamps)."""

    engine_name: str

    def transcribe(
        self,
        stem: Stem,
        language: LanguageCode = LanguageCode.AUTO,
    ) -> Sequence[TranscriptSegment]: ...


@runtime_checkable
class ComputeWorker(Protocol):
    """Abstração de execução GPU (Colab inicialmente, GPU local futuramente)."""

    worker_name: str

    def is_available(self) -> bool: ...

    def run_task(self, task_name: str, payload: dict[str, object]) -> dict[str, object]: ...


@runtime_checkable
class Fingerprinter(Protocol):
    """Identificação acústica rápida (Fast Path)."""

    provider_name: str

    def identify(self, audio_path: str) -> Sequence[ScoredCandidate]: ...


@runtime_checkable
class SearchProvider(Protocol):
    """Provedor de busca textual/dorking/API de letras."""

    provider_name: str

    def search(self, query: SearchQuery, max_results: int = 5) -> Sequence[SearchHit]: ...


@runtime_checkable
class LyricsFetcher(Protocol):
    """Coleta e normaliza a letra completa a partir de uma URL/hit."""

    source_name: str

    def supports(self, url: str) -> bool: ...

    def fetch(self, hit: SearchHit) -> LyricDocument | None: ...


@runtime_checkable
class LanguageProfile(Protocol):
    """Perfil linguístico plugável (PT-BR, EN, ...)."""

    code: LanguageCode

    def normalize_tokens(self, text: str) -> list[str]: ...

    def phonetic_encode(self, token: str) -> str: ...

    def is_stopword(self, token: str) -> bool: ...

    def is_hallucination(self, text: str) -> bool: ...

    def distinctiveness_weight(self, token: str) -> float: ...


@runtime_checkable
class LyricSearchEnginePort(Protocol):
    """Fachada do sub-pacote isolado lyric_search_engine."""

    def identify_from_transcript(self, bundle: TranscriptBundle) -> VerificationReport: ...


@runtime_checkable
class DecisionEnginePort(Protocol):
    """Motor de decisão seletiva em 3 estados."""

    def decide(
        self,
        report: VerificationReport,
        regime: AudioRegime,
        duration_seconds: float | None = None,
    ) -> IdentificationResult: ...
