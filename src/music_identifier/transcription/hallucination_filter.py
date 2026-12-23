"""Filtro determinístico de alucinações e loops de decodificação ASR."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from music_identifier.domain.models import TranscriptSegment

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CHAR_RUN_RE = re.compile(r"([a-z])\1{4,}")

_HALLUCINATION_PHRASES = (
    "obrigado por assistir",
    "obrigada por assistir",
    "inscreva se",
    "legendas pela comunidade",
    "o que e isso",
    "acropole e um movimento filosofico",
    "movimento filosofico internacional",
    "parabens goncalo",
    "jesus flores",
    "thanks for watching",
    "thank you for watching",
    "merry christmas",
    "happy new year",
    "subscribe to my channel",
    "subtitles by",
)

_HALLUCINATION_WORDS = frozenset(
    {
        "obrigado",
        "obrigada",
        "amem",
        "tchau",
        "inscreva",
        "legendas",
        "musica",
        "subscribe",
        "subtitles",
        "bye",
        "amen",
    }
)


def _normalize(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _TOKEN_RE.findall(stripped)


def _has_contiguous_ngram_loop(tokens: Sequence[str], min_repeats: int = 3) -> bool:
    """Detecta repetição imediata idêntica (ex.: 'olá nome olá nome olá nome')."""
    n = len(tokens)
    for size in range(1, min(6, n // min_repeats + 1)):
        for start in range(n - size * min_repeats + 1):
            unit = tuple(tokens[start : start + size])
            repeats = 1
            cursor = start + size
            while cursor + size <= n and tuple(tokens[cursor : cursor + size]) == unit:
                repeats += 1
                cursor += size
            if repeats >= min_repeats:
                return True
    return False


class HallucinationFilter:
    """Descarta alucinações clássicas, loops e segmentos de confiança nula."""

    def __init__(
        self,
        max_compression_ratio: float = 2.4,
        min_short_word_prob: float = 0.15,
    ) -> None:
        self._max_compression_ratio = max_compression_ratio
        self._min_short_word_prob = min_short_word_prob

    def rejection_reason(self, segment: TranscriptSegment) -> str | None:
        """Retorna o motivo do descarte ou None se o segmento for aproveitável."""
        tokens = _normalize(segment.text)
        if not tokens:
            return "vazio"
        clean = " ".join(tokens)

        if (
            segment.compression_ratio is not None
            and segment.compression_ratio > self._max_compression_ratio
        ):
            return f"compression_ratio={segment.compression_ratio:.2f}"

        if _CHAR_RUN_RE.search(clean):
            return "sequencia_caractere_repetido"

        if any(phrase in clean for phrase in _HALLUCINATION_PHRASES):
            return "frase_alucinacao"

        if all(tok in _HALLUCINATION_WORDS for tok in tokens):
            return "palavra_alucinacao"

        if _has_contiguous_ngram_loop(tokens, min_repeats=3):
            return "loop_contiguo"

        if len(tokens) <= 2 and segment.words:
            probs = [w.prob for w in segment.words if w.prob is not None]
            if probs and (sum(probs) / len(probs)) < self._min_short_word_prob:
                return "baixa_probabilidade_curto"

        return None

    def filter_segments(
        self,
        segments: Sequence[TranscriptSegment],
    ) -> tuple[list[TranscriptSegment], list[tuple[TranscriptSegment, str]]]:
        """Separa segmentos mantidos dos descartados (com motivo)."""
        kept: list[TranscriptSegment] = []
        dropped: list[tuple[TranscriptSegment, str]] = []
        for seg in segments:
            reason = self.rejection_reason(seg)
            if reason is None:
                kept.append(seg)
            else:
                dropped.append((seg, reason))
        return kept, dropped
