"""Camada de orquestração híbrida e factory de composição."""

from music_identifier.orchestration.factory import RuntimeContext, build_orchestrator
from music_identifier.orchestration.pipeline import (
    IdentificationOrchestrator,
    PipelineProfile,
)

__all__ = [
    "IdentificationOrchestrator",
    "PipelineProfile",
    "RuntimeContext",
    "build_orchestrator",
]
