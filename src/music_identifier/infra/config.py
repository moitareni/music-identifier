"""Carregamento tipado de configuração (YAML + variáveis de ambiente)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from music_identifier.domain.policies import LanguageCode, ThresholdConfig


class ProviderConfig(BaseModel):
    """Configuração genérica de um provedor plugável."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    base_url: str | None = None
    rate_per_second: float = Field(default=0.5, gt=0.0)
    jitter_min: float = Field(default=0.0, ge=0.0)
    jitter_max: float = Field(default=0.0, ge=0.0)


class SearchConfig(BaseModel):
    """Configuração do motor de busca e verificação de letras."""

    model_config = ConfigDict(extra="forbid")

    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class ComputeConfig(BaseModel):
    """Configuração da camada de execução GPU (Colab inicialmente, local futuramente)."""

    model_config = ConfigDict(extra="forbid")

    worker: Literal["colab", "local"] = "colab"
    colab_session: str = "music-identifier"
    default_gpu: str = "L4"
    fallback_gpu: str = "T4"


class AppConfig(BaseSettings):
    """Configuração raiz do MusicIdentifier."""

    model_config = SettingsConfigDict(
        env_prefix="MUSIC_ID_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    profile: Literal["fast", "balanced", "deep_live"] = "balanced"
    languages: list[LanguageCode] = Field(
        default_factory=lambda: [LanguageCode.PT, LanguageCode.EN]
    )
    cache_db: str = "data/cache.db"
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    fingerprinting: dict[str, ProviderConfig] = Field(default_factory=dict)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Esperado mapeamento YAML em {path}, recebido {type(raw).__name__}")
    return raw


def load_config(
    config_path: Path | str = "configs/default.yaml",
    thresholds_path: Path | str = "configs/thresholds.yaml",
) -> AppConfig:
    """Carrega configuração principal + limiares de decisão a partir de YAML."""
    base_data = _read_yaml(Path(config_path))
    thresholds_data = _read_yaml(Path(thresholds_path))
    thresholds = ThresholdConfig.model_validate(thresholds_data)
    base_data["thresholds"] = thresholds.model_dump()
    return AppConfig.model_validate(base_data)
