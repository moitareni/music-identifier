"""Entidades e DTOs imutáveis do domínio puro."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from music_identifier.domain.policies import (
    AudioRegime,
    EvidenceSource,
    IdentificationStatus,
    LanguageCode,
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def canonicalize_text(text: str) -> str:
    """Normaliza texto para chave canônica (sem acentos, minúsculas, espaços simples)."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return _NON_ALNUM_RE.sub(" ", without_accents).strip()


class AudioInput(BaseModel):
    """Entrada blind de áudio: proíbe campos extras como título/descrição/metadados."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    opaque_id: str = Field(min_length=1)
    audio_path: str = Field(min_length=1)
    duration_seconds: float | None = Field(default=None, gt=0.0)
    language_hint: LanguageCode = LanguageCode.AUTO


class AudioTriage(BaseModel):
    """Diagnóstico acústico inicial para roteamento híbrido."""

    model_config = ConfigDict(frozen=True)

    duration_seconds: float = Field(ge=0.0)
    estimated_snr_db: float | None = None
    speech_over_music_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    recommended_regime: AudioRegime = AudioRegime.UNKNOWN
    should_run_cass: bool = False


class Stem(BaseModel):
    """Referência a um stem de áudio separado."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["vocals", "music", "speech", "other"]
    path: str = Field(min_length=1)
    sample_rate: int = Field(gt=0)
    model_name: str = Field(min_length=1)
    mean_db: float | None = None


class WordToken(BaseModel):
    """Token individual com timestamp e probabilidade opcional do ASR."""

    model_config = ConfigDict(frozen=True)

    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    prob: float | None = Field(default=None, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """Segmento transcrito por um motor ASR específico."""

    model_config = ConfigDict(frozen=True)

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    asr_engine: str = Field(min_length=1)
    avg_logprob: float | None = None
    no_speech_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    compression_ratio: float | None = None
    words: tuple[WordToken, ...] = ()


class TranscriptBundle(BaseModel):
    """Conjunto de transcrições (um ou mais motores ASR) de um áudio."""

    model_config = ConfigDict(frozen=True)

    opaque_id: str = Field(min_length=1)
    language: LanguageCode = LanguageCode.AUTO
    duration_seconds: float | None = Field(default=None, gt=0.0)
    segments: tuple[TranscriptSegment, ...] = ()
    engines_used: tuple[str, ...] = ()

    def segments_by_engine(self, engine: str) -> tuple[TranscriptSegment, ...]:
        """Retorna apenas os segmentos produzidos pelo motor ASR informado."""
        return tuple(seg for seg in self.segments if seg.asr_engine == engine)

    @property
    def total_words(self) -> int:
        """Contagem aproximada de palavras considerando o texto de todos os segmentos."""
        return sum(len(seg.text.split()) for seg in self.segments if seg.text.strip())


class QueryWindow(BaseModel):
    """Janela candidata para planejamento de consultas de busca."""

    model_config = ConfigDict(frozen=True)

    words: tuple[str, ...] = Field(min_length=1)
    lane: Literal["consensus", "confidence", "distinctiveness"]
    confidence: float
    distinctiveness: float
    cross_asr_agreement: float = Field(default=0.0, ge=0.0, le=1.0)
    word_prob_geo: float | None = Field(default=None, ge=0.0, le=1.0)
    occurrences: int = Field(default=1, ge=1)
    timestamps: tuple[float, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """Texto linear da janela."""
        return " ".join(self.words)


class SearchQuery(BaseModel):
    """Consulta planejada para envio aos provedores de busca."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    site: str | None = None
    wave: int = Field(default=1, ge=1)
    lane: str = "general"
    paired: bool = False


class SearchHit(BaseModel):
    """Resultado bruto retornado por um provedor de busca."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(min_length=1)
    url: str = Field(min_length=1)
    title: str
    artist: str | None = None
    track: str | None = None
    rank: int = Field(ge=1)
    snippet: str = ""


class TrackIdentity(BaseModel):
    """Identidade canônica de uma faixa independente da fonte."""

    model_config = ConfigDict(frozen=True)

    artist: str = Field(min_length=1)
    track: str = Field(min_length=1)
    canonical_key: str = ""

    @model_validator(mode="after")
    def _ensure_canonical_key(self) -> TrackIdentity:
        if not self.canonical_key:
            key = f"{canonicalize_text(self.artist)}::{canonicalize_text(self.track)}"
            object.__setattr__(self, "canonical_key", key)
        return self


class LyricDocument(BaseModel):
    """Letra completa normalizada para verificação profunda."""

    model_config = ConfigDict(frozen=True)

    identity: TrackIdentity
    source: str = Field(min_length=1)
    url: str | None = None
    raw_lyrics: str
    cleaned_lines: tuple[str, ...] = ()


class AlignedEvidence(BaseModel):
    """Evidência auditável ligando um trecho ouvido a um candidato."""

    model_config = ConfigDict(frozen=True)

    source: EvidenceSource
    timestamp_start: float | None = Field(default=None, ge=0.0)
    timestamp_end: float | None = Field(default=None, ge=0.0)
    heard_text: str
    matched_lyric: str
    score: float
    asr_engine: str | None = None


class ScoredCandidate(BaseModel):
    """Candidato ranqueado após verificação profunda de evidências."""

    model_config = ConfigDict(frozen=True)

    identity: TrackIdentity
    total_score: float
    lexical_score: float = 0.0
    phonetic_score: float = 0.0
    temporal_score: float = 0.0
    corroboration_score: float = 0.0
    distinct_time_regions: int = Field(default=0, ge=0)
    monotonic_matches: int = Field(default=0, ge=0)
    providers: tuple[str, ...] = ()
    evidences: tuple[AlignedEvidence, ...] = ()
    urls: tuple[str, ...] = ()


class VerificationReport(BaseModel):
    """Saída do motor independente lyric_search_engine."""

    model_config = ConfigDict(frozen=True)

    opaque_id: str = Field(min_length=1)
    queries_executed: int = Field(default=0, ge=0)
    candidates: tuple[ScoredCandidate, ...] = ()
    providers_used: tuple[str, ...] = ()
    providers_degraded: tuple[str, ...] = ()
    stopped_early: bool = False


class StageTiming(BaseModel):
    """Telemetria de tempo e metadados técnicos de um estágio."""

    model_config = ConfigDict(frozen=True)

    stage: str = Field(min_length=1)
    elapsed_seconds: float = Field(ge=0.0)
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)


class IdentificationResult(BaseModel):
    """Resultado final entregue pelo MusicIdentifier."""

    model_config = ConfigDict(frozen=True)

    opaque_id: str = Field(min_length=1)
    status: IdentificationStatus
    regime: AudioRegime
    confidence: float = Field(ge=0.0, le=1.0)
    margin_ratio: float | None = Field(default=None, ge=0.0)
    top_match: ScoredCandidate | None = None
    candidates: tuple[ScoredCandidate, ...] = ()
    reason: str
    timings: tuple[StageTiming, ...] = ()
