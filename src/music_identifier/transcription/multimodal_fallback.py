"""Interface opcional para fallback multimodal de nuvem (ex.: Gemini Audio)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from music_identifier.domain.models import Stem, TranscriptSegment
from music_identifier.domain.policies import LanguageCode


@runtime_checkable
class MultimodalTranscriber(Protocol):
    """Fallback opcional acionado apenas quando o comitê local falha."""

    engine_name: str

    def transcribe(
        self,
        stem: Stem,
        language: LanguageCode = LanguageCode.AUTO,
    ) -> list[TranscriptSegment]: ...


class NoOpMultimodalFallback:
    """Implementação padrão desabilitada (zero custo externo)."""

    engine_name: str = "none"

    def transcribe(
        self,
        stem: Stem,
        language: LanguageCode = LanguageCode.AUTO,
    ) -> list[TranscriptSegment]:
        return []
