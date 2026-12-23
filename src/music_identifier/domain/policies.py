"""Políticas puras de domínio, enums e configuração de limiares."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IdentificationStatus(StrEnum):
    """Estado final da decisão (predição seletiva em 3 estados)."""

    CONFIRMED = "confirmed"
    CANDIDATES = "candidates"
    UNIDENTIFIED = "unidentified"


class AudioRegime(StrEnum):
    """Regime acústico detectado para seleção de limiares e rota."""

    FAST_PATH_RECORDED = "fast_path_recorded"
    LONG_LIVE = "long_live"
    SHORT_CLIP = "short_clip"
    LOW_SNR_NOISY = "low_snr_noisy"
    UNKNOWN = "unknown"


class EvidenceSource(StrEnum):
    """Origem de uma evidência alinhada a um candidato."""

    FINGERPRINT = "fingerprint"
    LYRICS_LEXICAL = "lyrics_lexical"
    LYRICS_PHONETIC = "lyrics_phonetic"
    TEMPORAL_ALIGNMENT = "temporal_alignment"
    CROSS_ASR = "cross_asr"
    SEARCH_SERP = "search_serp"


class LanguageCode(StrEnum):
    """Idiomas prioritários (ADR-004)."""

    PT = "pt"
    EN = "en"
    AUTO = "auto"


class ThresholdConfig(BaseModel):
    """Limiares de decisão adaptativos por regime."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    long_confirmed_score: float = Field(default=0.72, ge=0.0, le=1.0)
    long_candidates_score: float = Field(default=0.42, ge=0.0, le=1.0)
    long_min_margin: float = Field(default=1.6, ge=1.0)
    long_min_regions: int = Field(default=2, ge=1)

    short_confirmed_score: float = Field(default=0.78, ge=0.0, le=1.0)
    short_candidates_score: float = Field(default=0.45, ge=0.0, le=1.0)
    short_min_margin: float = Field(default=1.8, ge=1.0)

    noisy_confirmed_score: float = Field(default=0.80, ge=0.0, le=1.0)
    noisy_candidates_score: float = Field(default=0.48, ge=0.0, le=1.0)
    noisy_min_margin: float = Field(default=2.0, ge=1.0)
    noisy_min_ordered_matches: int = Field(default=3, ge=1)

    region_gap_seconds: float = Field(default=12.0, gt=0.0)
    min_distinctiveness_idf: float = Field(default=0.35, ge=0.0, le=1.0)
    calibrated: bool = False

    @model_validator(mode="after")
    def _validate_ordering(self) -> ThresholdConfig:
        pairs = (
            ("long", self.long_confirmed_score, self.long_candidates_score),
            ("short", self.short_confirmed_score, self.short_candidates_score),
            ("noisy", self.noisy_confirmed_score, self.noisy_candidates_score),
        )
        for regime, confirmed, candidates in pairs:
            if confirmed <= candidates:
                msg = (
                    f"{regime}_confirmed_score ({confirmed}) deve ser maior que "
                    f"{regime}_candidates_score ({candidates})"
                )
                raise ValueError(msg)
        return self
