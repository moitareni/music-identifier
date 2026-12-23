"""Verificador profundo de letras: lexical + fonético Smith-Waterman + cobertura temporal."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence

from music_identifier.domain.models import (
    AlignedEvidence,
    LyricDocument,
    ScoredCandidate,
    TranscriptBundle,
    TranscriptSegment,
)
from music_identifier.domain.policies import EvidenceSource
from music_identifier.domain.ports import LanguageProfile
from music_identifier.lyric_search_engine.federation import FusedCandidate
from music_identifier.lyric_search_engine.phonetic import smith_waterman_phonetic


def _ngrams(tokens: Sequence[str], size: int) -> list[tuple[str, ...]]:
    if len(tokens) < size:
        return []
    return [tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]


def _longest_non_decreasing_len(positions: Sequence[int]) -> int:
    """Tamanho da maior subsequência não-decrescente (ordem temporal ≈ ordem na letra)."""
    tails: list[int] = []
    for pos in positions:
        idx = bisect_left(tails, pos + 1)
        if idx == len(tails):
            tails.append(pos)
        else:
            tails[idx] = pos
    return len(tails)


def _count_distinct_regions(timestamps: Sequence[float], gap_seconds: float) -> int:
    if not timestamps:
        return 0
    ordered = sorted(timestamps)
    regions = 1
    anchor = ordered[0]
    for ts in ordered[1:]:
        if ts - anchor >= gap_seconds:
            regions += 1
            anchor = ts
    return regions


def _segment_word_prob_factor(seg: TranscriptSegment) -> float:
    probs = [w.prob for w in seg.words if w.prob is not None]
    if not probs:
        return 1.0
    mean_p = sum(probs) / len(probs)
    return 0.65 + 0.55 * mean_p


class DeepLyricVerifier:
    """Confronta a letra completa de cada candidato contra toda a transcrição."""

    def __init__(self, max_compression_ratio: float = 2.4) -> None:
        self._max_compression_ratio = max_compression_ratio

    def _usable_segments(
        self,
        bundle: TranscriptBundle,
        profile: LanguageProfile,
    ) -> list[TranscriptSegment]:
        out: list[TranscriptSegment] = []
        for seg in bundle.segments:
            if not seg.text.strip():
                continue
            if seg.compression_ratio is not None and (
                seg.compression_ratio > self._max_compression_ratio
            ):
                continue
            if profile.is_hallucination(seg.text):
                continue
            out.append(seg)
        return out

    def verify(
        self,
        bundle: TranscriptBundle,
        candidate: FusedCandidate,
        doc: LyricDocument,
        profile: LanguageProfile,
        region_gap_seconds: float = 12.0,
        min_distinctiveness_idf: float = 0.35,
    ) -> ScoredCandidate:
        """Calcula o score composto verificando evidências lexicais, fonéticas e temporais."""
        lyric_text = "\n".join(doc.cleaned_lines) if doc.cleaned_lines else doc.raw_lyrics
        lyric_tokens = profile.normalize_tokens(lyric_text)
        if not lyric_tokens:
            return ScoredCandidate(
                identity=candidate.identity,
                total_score=0.0,
                providers=candidate.providers,
                urls=candidate.urls,
            )

        lyric_ngrams: dict[tuple[str, ...], int] = {}
        for size in (2, 3, 4, 5):
            for idx in range(len(lyric_tokens) - size + 1):
                gram = tuple(lyric_tokens[idx : idx + size])
                lyric_ngrams.setdefault(gram, idx)

        segments = self._usable_segments(bundle, profile)
        if not segments:
            return ScoredCandidate(
                identity=candidate.identity,
                total_score=0.0,
                providers=candidate.providers,
                urls=candidate.urls,
            )

        raw_lex = 0.0
        seen_lex_grams: set[tuple[str, ...]] = set()
        evidences: list[AlignedEvidence] = []
        matched_timestamps: list[float] = []
        ordered_positions: list[tuple[float, int]] = []
        matched_engines: set[str] = set()
        best_distinctiveness = 0.0
        phonetic_hits_score = 0.0

        for seg in segments:
            heard_tokens = profile.normalize_tokens(seg.text)
            if not heard_tokens:
                continue

            prob_factor = _segment_word_prob_factor(seg)

            # 1) Evidência lexical (n-gramas 2..5)
            seg_best_gram_score = 0.0
            seg_best_gram_text = ""
            seg_best_gram_pos: int | None = None
            for size in (5, 4, 3, 2):
                for gram in _ngrams(heard_tokens, size):
                    if gram not in lyric_ngrams:
                        continue
                    content = [t for t in gram if not profile.is_stopword(t)]
                    if not content:
                        continue
                    avg_dist = sum(profile.distinctiveness_weight(t) for t in content) / len(
                        content
                    )
                    best_distinctiveness = max(best_distinctiveness, avg_dist)
                    gram_weight = (size * 0.9) * (0.35 + avg_dist) * prob_factor
                    if gram not in seen_lex_grams:
                        seen_lex_grams.add(gram)
                        raw_lex += gram_weight
                    if gram_weight > seg_best_gram_score:
                        seg_best_gram_score = gram_weight
                        seg_best_gram_text = " ".join(gram)
                        seg_best_gram_pos = lyric_ngrams[gram]

            if seg_best_gram_score > 0.0 and seg_best_gram_pos is not None:
                matched_timestamps.append(seg.start)
                ordered_positions.append((seg.start, seg_best_gram_pos))
                matched_engines.add(seg.asr_engine)
                evidences.append(
                    AlignedEvidence(
                        source=EvidenceSource.LYRICS_LEXICAL,
                        timestamp_start=seg.start,
                        timestamp_end=seg.end,
                        heard_text=seg.text,
                        matched_lyric=seg_best_gram_text,
                        score=round(min(1.0, seg_best_gram_score / 4.5), 4),
                        asr_engine=seg.asr_engine,
                    )
                )

            # 2) Evidência fonética local (Smith-Waterman)
            alignment = smith_waterman_phonetic(heard_tokens, lyric_tokens, profile)
            if alignment.normalized_score >= 0.58 and alignment.matched_tokens >= 2:
                span_tokens = lyric_tokens[
                    alignment.lyric_start_idx : alignment.lyric_end_idx + 1
                ]
                span_content = [t for t in span_tokens if not profile.is_stopword(t)]
                if span_content:
                    span_dist = sum(profile.distinctiveness_weight(t) for t in span_content) / len(
                        span_content
                    )
                    best_distinctiveness = max(best_distinctiveness, span_dist)
                    phonetic_hits_score += alignment.normalized_score * (0.4 + span_dist)
                    matched_timestamps.append(seg.start)
                    ordered_positions.append((seg.start, alignment.lyric_start_idx))
                    matched_engines.add(seg.asr_engine)
                    evidences.append(
                        AlignedEvidence(
                            source=EvidenceSource.LYRICS_PHONETIC,
                            timestamp_start=seg.start,
                            timestamp_end=seg.end,
                            heard_text=seg.text,
                            matched_lyric=" ".join(span_tokens),
                            score=alignment.normalized_score,
                            asr_engine=seg.asr_engine,
                        )
                    )

        lexical_score = 1.0 - math.exp(-raw_lex / 12.0)
        phonetic_score = 1.0 - math.exp(-phonetic_hits_score / 2.2)

        distinct_regions = _count_distinct_regions(matched_timestamps, region_gap_seconds)
        ordered_positions.sort(key=lambda pair: pair[0])
        # Deduplica timestamps próximos preservando a primeira ocorrência na letra
        compact_positions: list[int] = []
        last_ts = -1e9
        for ts, pos in ordered_positions:
            if ts - last_ts >= 3.0:
                compact_positions.append(pos)
                last_ts = ts
        monotonic_matches = _longest_non_decreasing_len(compact_positions)

        temporal_score = min(
            1.0,
            0.22 * distinct_regions + 0.14 * max(0, monotonic_matches - 1),
        )

        asr_bonus = 0.55 if len(matched_engines) >= 2 else (0.20 if matched_engines else 0.0)
        provider_bonus = min(0.25, 0.12 * max(0, len(candidate.providers) - 1))
        query_bonus = min(0.20, 0.08 * max(0, candidate.query_matches - 1))
        corroboration_score = min(1.0, asr_bonus + provider_bonus + query_bonus)

        total_score = (
            0.35 * lexical_score
            + 0.30 * phonetic_score
            + 0.25 * temporal_score
            + 0.10 * corroboration_score
        )

        # Bloqueia frases clichês genéricas isoladas em apenas 1 região temporal
        if best_distinctiveness < min_distinctiveness_idf and distinct_regions <= 1:
            total_score *= 0.55

        evidences.sort(key=lambda ev: -ev.score)
        return ScoredCandidate(
            identity=candidate.identity,
            total_score=round(min(1.0, max(0.0, total_score)), 4),
            lexical_score=round(lexical_score, 4),
            phonetic_score=round(phonetic_score, 4),
            temporal_score=round(temporal_score, 4),
            corroboration_score=round(corroboration_score, 4),
            distinct_time_regions=distinct_regions,
            monotonic_matches=monotonic_matches,
            providers=candidate.providers,
            evidences=tuple(evidences[:10]),
            urls=candidate.urls,
        )
