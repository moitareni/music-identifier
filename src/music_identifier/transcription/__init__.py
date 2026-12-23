"""Comitê Dual-ASR isolado, filtro de alucinações e fusão de transcrições."""

from music_identifier.transcription.fuser import (
    DualASRCommittee,
    FusionDiagnostics,
    TranscriptFuser,
)
from music_identifier.transcription.hallucination_filter import HallucinationFilter
from music_identifier.transcription.multimodal_fallback import (
    MultimodalTranscriber,
    NoOpMultimodalFallback,
)
from music_identifier.transcription.qwen_asr_adapter import QwenASRTranscriber
from music_identifier.transcription.whisper_adapter import WhisperTranscriber
from music_identifier.transcription.worker_protocol import (
    WorkerTaskRequest,
    WorkerTaskResponse,
    run_isolated_python_worker,
)

__all__ = [
    "DualASRCommittee",
    "FusionDiagnostics",
    "HallucinationFilter",
    "MultimodalTranscriber",
    "NoOpMultimodalFallback",
    "QwenASRTranscriber",
    "TranscriptFuser",
    "WhisperTranscriber",
    "WorkerTaskRequest",
    "WorkerTaskResponse",
    "run_isolated_python_worker",
]
