"""Fusão Dual-ASR (Whisper x Qwen) e orquestração do comitê com escalonamento condicional."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from music_identifier.audio_pipeline.segmentation import SingingAwareSegmenter
from music_identifier.domain.models import AudioInput, Stem, TranscriptBundle, TranscriptSegment
from music_identifier.domain.policies import LanguageCode
from music_identifier.domain.ports import AudioSeparator, Transcriber
from music_identifier.infra.telemetry import PipelineTelemetry
from music_identifier.transcription.hallucination_filter import HallucinationFilter
from music_identifier.transcription.multimodal_fallback import (
    MultimodalTranscriber,
    NoOpMultimodalFallback,
)
from music_identifier.transcription.qwen_asr_adapter import QwenASRTranscriber

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return set(_TOKEN_RE.findall(stripped))


class FusionDiagnostics(BaseModel):
    """Diagnóstico objetivo da qualidade da transcrição fundida."""

    model_config = ConfigDict(frozen=True)

    kept_segments: int
    dropped_hallucinations: int
    engines_used: tuple[str, ...]
    cross_asr_overlap_ratio: float
    mean_word_prob: float | None = None
    should_escalate_separation: bool = False
    escalated_to_fallback: bool = False


class TranscriptFuser:
    """Funde hipóteses de múltiplos motores ASR preservando divergências úteis."""

    def __init__(
        self,
        hallucination_filter: HallucinationFilter | None = None,
        overlap_tolerance_seconds: float = 6.0,
        min_usable_segments: int = 3,
    ) -> None:
        self._filter = hallucination_filter or HallucinationFilter()
        self._overlap_tolerance = overlap_tolerance_seconds
        self._min_usable_segments = min_usable_segments

    def _compute_cross_asr_overlap(self, segments: Sequence[TranscriptSegment]) -> float:
        engines = sorted({s.asr_engine for s in segments})
        if len(engines) < 2:
            return 0.0
        primary, secondary = engines[0], engines[1]
        p_segs = [s for s in segments if s.asr_engine == primary]
        s_segs = [s for s in segments if s.asr_engine == secondary]
        if not p_segs or not s_segs:
            return 0.0

        matched = 0
        for ps in p_segs:
            p_toks = _tokens(ps.text)
            if not p_toks:
                continue
            for ss in s_segs:
                if (
                    ss.end < ps.start - self._overlap_tolerance
                    or ss.start > ps.end + self._overlap_tolerance
                ):
                    continue
                s_toks = _tokens(ss.text)
                if not s_toks:
                    continue
                if len(p_toks & s_toks) / min(len(p_toks), len(s_toks)) >= 0.35:
                    matched += 1
                    break
        return round(matched / len(p_segs), 4)

    def fuse(
        self,
        opaque_id: str,
        language: LanguageCode,
        duration_seconds: float | None,
        segments_by_engine: Mapping[str, Sequence[TranscriptSegment]],
    ) -> tuple[TranscriptBundle, FusionDiagnostics]:
        kept_all: list[TranscriptSegment] = []
        dropped_count = 0
        engines_used: list[str] = []

        for engine_name, raw_segments in segments_by_engine.items():
            if not raw_segments:
                continue
            engines_used.append(engine_name)
            kept, dropped = self._filter.filter_segments(raw_segments)
            kept_all.extend(kept)
            dropped_count += len(dropped)

        kept_all.sort(key=lambda s: (s.start, s.asr_engine))

        probs = [
            w.prob
            for seg in kept_all
            for w in seg.words
            if w.prob is not None
        ]
        mean_word_prob = round(sum(probs) / len(probs), 4) if probs else None
        overlap = self._compute_cross_asr_overlap(kept_all)

        low_count = len(kept_all) < self._min_usable_segments
        low_quality_pair = (
            len(engines_used) >= 2
            and overlap < 0.15
            and (mean_word_prob is None or mean_word_prob < 0.45)
        )
        should_escalate = low_count or low_quality_pair

        bundle = TranscriptBundle(
            opaque_id=opaque_id,
            language=language,
            duration_seconds=duration_seconds,
            segments=tuple(kept_all),
            engines_used=tuple(engines_used),
        )
        diagnostics = FusionDiagnostics(
            kept_segments=len(kept_all),
            dropped_hallucinations=dropped_count,
            engines_used=tuple(engines_used),
            cross_asr_overlap_ratio=overlap,
            mean_word_prob=mean_word_prob,
            should_escalate_separation=should_escalate,
        )
        return bundle, diagnostics


class DualASRCommittee:
    """Executa separação adaptativa + Whisper + Qwen3-ASR + fusão com escalonamento."""

    def __init__(
        self,
        primary_separator: AudioSeparator,
        whisper: Transcriber,
        qwen: QwenASRTranscriber | Transcriber | None = None,
        fallback_separator: AudioSeparator | None = None,
        segmenter: SingingAwareSegmenter | None = None,
        fuser: TranscriptFuser | None = None,
        multimodal_fallback: MultimodalTranscriber | None = None,
    ) -> None:
        self._primary_sep = primary_separator
        self._fallback_sep = fallback_separator
        self._whisper = whisper
        self._qwen = qwen
        self._segmenter = segmenter or SingingAwareSegmenter()
        self._fuser = fuser or TranscriptFuser()
        self._multimodal = multimodal_fallback or NoOpMultimodalFallback()

    def _pick_vocal_stem(self, stems: Sequence[Stem]) -> Stem:
        for stem in stems:
            if stem.kind == "vocals":
                return stem
        if not stems:
            raise RuntimeError("Separador não retornou nenhum stem de áudio.")
        return stems[0]

    def _transcribe_stem(
        self,
        stem: Stem,
        language: LanguageCode,
        tag_suffix: str = "",
    ) -> dict[str, list[TranscriptSegment]]:
        ranges: list[tuple[float, float]] | None = None
        if Path(stem.path).exists():
            ranges = self._segmenter.segment(stem.path) or None

        out: dict[str, list[TranscriptSegment]] = {}
        w_key = f"{self._whisper.engine_name}{tag_suffix}"
        out[w_key] = list(self._whisper.transcribe(stem, language=language))

        if self._qwen is not None:
            q_key = f"{self._qwen.engine_name}{tag_suffix}"
            if isinstance(self._qwen, QwenASRTranscriber):
                q_segs = self._qwen.transcribe(stem, language=language, segments=ranges)
            else:
                q_segs = list(self._qwen.transcribe(stem, language=language))
            out[q_key] = q_segs
        return out

    def run(
        self,
        audio: AudioInput,
        output_dir: str,
        telemetry: PipelineTelemetry | None = None,
    ) -> tuple[TranscriptBundle, FusionDiagnostics]:
        if telemetry is not None:
            with telemetry.track("separate_primary", model=self._primary_sep.name):
                primary_stem = self._pick_vocal_stem(self._primary_sep.separate(audio, output_dir))
            with telemetry.track("transcribe_primary"):
                segments_map = self._transcribe_stem(primary_stem, audio.language_hint)
        else:
            primary_stem = self._pick_vocal_stem(self._primary_sep.separate(audio, output_dir))
            segments_map = self._transcribe_stem(primary_stem, audio.language_hint)

        bundle, diagnostics = self._fuser.fuse(
            opaque_id=audio.opaque_id,
            language=audio.language_hint,
            duration_seconds=audio.duration_seconds,
            segments_by_engine=segments_map,
        )

        if diagnostics.should_escalate_separation and self._fallback_sep is not None:
            if telemetry is not None:
                with telemetry.track("separate_fallback", model=self._fallback_sep.name):
                    fb_stem = self._pick_vocal_stem(self._fallback_sep.separate(audio, output_dir))
                with telemetry.track("transcribe_fallback"):
                    fb_map = self._transcribe_stem(
                        fb_stem,
                        audio.language_hint,
                        tag_suffix="+fb",
                    )
            else:
                fb_stem = self._pick_vocal_stem(self._fallback_sep.separate(audio, output_dir))
                fb_map = self._transcribe_stem(fb_stem, audio.language_hint, tag_suffix="+fb")

            merged_map = {**segments_map, **fb_map}
            bundle, diagnostics = self._fuser.fuse(
                opaque_id=audio.opaque_id,
                language=audio.language_hint,
                duration_seconds=audio.duration_seconds,
                segments_by_engine=merged_map,
            )
            diagnostics = diagnostics.model_copy(update={"escalated_to_fallback": True})

        if diagnostics.kept_segments == 0:
            mm_segs = self._multimodal.transcribe(primary_stem, language=audio.language_hint)
            if mm_segs:
                merged_mm = {**segments_map, self._multimodal.engine_name: mm_segs}
                bundle, diagnostics = self._fuser.fuse(
                    opaque_id=audio.opaque_id,
                    language=audio.language_hint,
                    duration_seconds=audio.duration_seconds,
                    segments_by_engine=merged_mm,
                )

        return bundle, diagnostics
