"""API HTTP opcional em FastAPI (requer extra 'api': uv sync --extra api)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from music_identifier.domain.models import TranscriptBundle
from music_identifier.domain.policies import AudioRegime
from music_identifier.infra.config import load_config
from music_identifier.orchestration.factory import build_orchestrator


class TranscriptRequest(BaseModel):
    """Payload JSON para identificação a partir de transcrição."""

    bundle: TranscriptBundle
    regime: AudioRegime = AudioRegime.LONG_LIVE
    mode: Literal["offline", "live"] = "live"


def create_app(
    config_path: Path | str = "configs/default.yaml",
    thresholds_path: Path | str = "configs/thresholds.yaml",
    offline_corpus_path: Path | str = "evaluation/fixtures/offline_corpus.json",
) -> Any:
    """Cria a aplicação FastAPI com import lazy."""
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI não está instalado. Instale com: uv sync --extra api"
        ) from exc

    api = FastAPI(title="MusicIdentifier API", version="0.1.0")

    @api.get("/health")  # type: ignore[untyped-decorator]
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/v1/identify-transcript")  # type: ignore[untyped-decorator]
    def identify_transcript(payload: TranscriptRequest) -> dict[str, Any]:
        cfg = load_config(config_path, thresholds_path)
        corpus = Path(offline_corpus_path) if payload.mode == "offline" else None
        with build_orchestrator(cfg, mode=payload.mode, offline_corpus_path=corpus) as ctx:
            report = ctx.lyric_engine.identify_from_transcript(payload.bundle)
            decision = ctx.decision_engine.decide(
                report,
                regime=payload.regime,
                duration_seconds=payload.bundle.duration_seconds,
            )
            return decision.model_dump()

    return api
