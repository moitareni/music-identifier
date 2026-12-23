"""Planejador adaptativo de consultas em 3 pistas e execução em ondas."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from rapidfuzz import fuzz

from music_identifier.domain.models import (
    QueryWindow,
    SearchQuery,
    TranscriptBundle,
    TranscriptSegment,
)
from music_identifier.domain.ports import LanguageProfile


class QueryPlanner:
    """Transforma um TranscriptBundle em janelas rankeadas e ondas de consultas."""

    def __init__(
        self,
        max_compression_ratio: float = 2.4,
        cross_asr_time_tolerance: float = 6.0,
        dedup_time_gap: float = 15.0,
    ) -> None:
        self._max_compression_ratio = max_compression_ratio
        self._cross_asr_time_tolerance = cross_asr_time_tolerance
        self._dedup_time_gap = dedup_time_gap

    def filter_segments(
        self,
        bundle: TranscriptBundle,
        profile: LanguageProfile,
    ) -> list[TranscriptSegment]:
        """Descarta segmentos vazios, alucinações clássicas e loops de decodificação."""
        kept: list[TranscriptSegment] = []
        for seg in bundle.segments:
            if not seg.text.strip():
                continue
            if seg.compression_ratio is not None and (
                seg.compression_ratio > self._max_compression_ratio
            ):
                continue
            if profile.is_hallucination(seg.text):
                continue
            kept.append(seg)
        return kept

    def _window_word_prob_geo(
        self,
        seg: TranscriptSegment,
        window: tuple[str, ...],
        profile: LanguageProfile,
    ) -> float | None:
        if not seg.words:
            return None
        target = set(window)
        probs = [
            max(1e-4, w.prob)
            for w in seg.words
            if w.prob is not None
            and any(tok in target for tok in profile.normalize_tokens(w.text))
        ]
        if not probs:
            return None
        return math.exp(sum(math.log(p) for p in probs) / len(probs))

    def _cross_asr_agreement(
        self,
        window: tuple[str, ...],
        window_start: float,
        window_end: float,
        engine: str,
        all_segments: Sequence[TranscriptSegment],
        profile: LanguageProfile,
    ) -> float:
        others = [
            seg
            for seg in all_segments
            if seg.asr_engine != engine
            and seg.end >= window_start - self._cross_asr_time_tolerance
            and seg.start <= window_end + self._cross_asr_time_tolerance
        ]
        if not others:
            return 0.0

        win_text = " ".join(window)
        win_phon = " ".join(profile.phonetic_encode(tok) for tok in window)
        best = 0.0
        for other in others:
            other_tokens = profile.normalize_tokens(other.text)
            if not other_tokens:
                continue
            other_text = " ".join(other_tokens)
            if win_text in other_text:
                return 1.0
            other_phon = " ".join(profile.phonetic_encode(tok) for tok in other_tokens)
            if win_phon and other_phon:
                sim = fuzz.partial_ratio(win_phon, other_phon) / 100.0
                if sim >= 0.78:
                    best = max(best, 0.75)
        return best

    def _is_redundant(self, candidate: QueryWindow, chosen: Sequence[QueryWindow]) -> bool:
        c_set = set(candidate.words)
        c_t = candidate.timestamps[0] if candidate.timestamps else 0.0
        for other in chosen:
            o_set = set(other.words)
            overlap = len(c_set & o_set)
            min_len = min(len(c_set), len(o_set))
            o_t = other.timestamps[0] if other.timestamps else 0.0
            if overlap >= max(1, min_len - 1) and abs(c_t - o_t) < self._dedup_time_gap:
                return True
        return False

    def extract_windows(
        self,
        bundle: TranscriptBundle,
        profile: LanguageProfile,
        sizes: Sequence[int] = (3, 4, 5),
    ) -> list[QueryWindow]:
        """Extrai e pontua janelas candidatas com 3 sinais ortogonais."""
        segments = self.filter_segments(bundle, profile)
        if not segments:
            return []

        occurrences: Counter[tuple[str, ...]] = Counter()
        starts: dict[tuple[str, ...], list[float]] = defaultdict(list)
        logprobs: dict[tuple[str, ...], list[float]] = defaultdict(list)
        word_probs: dict[tuple[str, ...], list[float]] = defaultdict(list)
        agreements: dict[tuple[str, ...], float] = defaultdict(float)

        for seg in segments:
            tokens = profile.normalize_tokens(seg.text)
            seen_in_seg: set[tuple[str, ...]] = set()
            for size in sizes:
                if len(tokens) < size:
                    continue
                for idx in range(len(tokens) - size + 1):
                    win = tuple(tokens[idx : idx + size])
                    if win in seen_in_seg:
                        continue
                    seen_in_seg.add(win)
                    occurrences[win] += 1
                    starts[win].append(seg.start)
                    if seg.avg_logprob is not None:
                        logprobs[win].append(seg.avg_logprob)
                    w_prob = self._window_word_prob_geo(seg, win, profile)
                    if w_prob is not None:
                        word_probs[win].append(w_prob)
                    agree = self._cross_asr_agreement(
                        win,
                        seg.start,
                        seg.end,
                        seg.asr_engine,
                        segments,
                        profile,
                    )
                    if agree > agreements[win]:
                        agreements[win] = agree

        windows: list[QueryWindow] = []
        for win, count in occurrences.items():
            content = [tok for tok in win if not profile.is_stopword(tok)]
            if not content:
                continue

            reasons: list[str] = []
            distinct_weights = [profile.distinctiveness_weight(tok) for tok in content]
            distinctiveness = sum(distinct_weights) / len(distinct_weights)
            if len(content) <= 1:
                distinctiveness = max(0.0, distinctiveness - 0.35)
                reasons.append("poucas palavras de conteúdo")

            confidence = 0.25 + 0.12 * min(len(content), 3)

            w_prob_geo: float | None = None
            if word_probs[win]:
                w_prob_geo = sum(word_probs[win]) / len(word_probs[win])
                confidence += (w_prob_geo - 0.5) * 0.9
                reasons.append(f"word_prob_geo={w_prob_geo:.2f}")

            if logprobs[win]:
                mean_lp = sum(logprobs[win]) / len(logprobs[win])
                confidence += max(-0.35, min(0.35, (mean_lp + 0.75) * 0.6))
                reasons.append(f"avg_logprob={mean_lp:.2f}")

            agree = agreements[win]
            if agree > 0.0:
                confidence += 0.85 * agree
                reasons.append(f"cross_asr={agree:.2f}")

            ts_sorted = tuple(sorted(starts[win]))
            spread = ts_sorted[-1] - ts_sorted[0] if len(ts_sorted) > 1 else 0.0
            if count > 1 and spread >= 10.0:
                confidence += min(2.0, 0.6 * (count - 1))
                reasons.append(f"repete {count}x em {spread:.0f}s")

            weird_isolated = [tok for tok in content if len(tok) >= 11]
            if weird_isolated and count == 1 and agree == 0.0:
                confidence -= 0.35
                reasons.append("palavra muito longa sem repetição/consenso")

            if agree >= 0.75:
                lane: str = "consensus"
            elif distinctiveness >= 0.65 and confidence < 0.75:
                lane = "distinctiveness"
            else:
                lane = "confidence"

            windows.append(
                QueryWindow(
                    words=win,
                    lane=lane,  # type: ignore[arg-type]
                    confidence=round(confidence, 4),
                    distinctiveness=round(distinctiveness, 4),
                    cross_asr_agreement=round(agree, 4),
                    word_prob_geo=round(w_prob_geo, 4) if w_prob_geo is not None else None,
                    occurrences=count,
                    timestamps=ts_sorted,
                    reasons=tuple(reasons),
                )
            )

        windows.sort(key=lambda w: -(w.confidence + 0.5 * w.distinctiveness))
        kept: list[QueryWindow] = []
        for candidate_win in windows:
            if not self._is_redundant(candidate_win, kept):
                kept.append(candidate_win)
        return kept

    def plan_wave(
        self,
        windows: Sequence[QueryWindow],
        wave: int = 1,
        sites: Sequence[str] = ("letras.mus.br",),
        budget: int = 6,
        already_queried: frozenset[str] = frozenset(),
        max_pairs: int = 2,
    ) -> list[SearchQuery]:
        """Monta uma onda de consultas intercalando consenso, confiança e distintividade."""
        if not windows or not sites or budget <= 0:
            return []

        consensus_q = sorted(
            [w for w in windows if w.cross_asr_agreement >= 0.75],
            key=lambda w: -(w.cross_asr_agreement + w.confidence + 0.3 * w.distinctiveness),
        )
        confidence_q = sorted(windows, key=lambda w: -(w.confidence + 0.1 * w.distinctiveness))
        distinct_q = sorted(windows, key=lambda w: -(w.distinctiveness + 0.25 * w.confidence))
        lanes: list[tuple[str, list[QueryWindow]]] = [
            ("consensus", consensus_q),
            ("confidence", confidence_q),
            ("distinctiveness", distinct_q),
        ]

        chosen: list[QueryWindow] = []
        queries: list[SearchQuery] = []
        seen_keys: set[str] = set(already_queried)

        primary_site = sites[0]
        if wave == 1:
            while len(queries) < budget and any(queue for _, queue in lanes):
                for lane_name, queue in lanes:
                    while queue:
                        win = queue.pop(0)
                        q_text = f'"{win.text}"'
                        q_key = f"{primary_site}::{q_text}"
                        if q_key in seen_keys or self._is_redundant(win, chosen):
                            continue
                        seen_keys.add(q_key)
                        chosen.append(win)
                        queries.append(
                            SearchQuery(
                                text=q_text,
                                site=primary_site,
                                wave=wave,
                                lane=lane_name,
                            )
                        )
                        break
                    if len(queries) >= budget:
                        break

            # Adiciona pares distantes do lote selecionado
            pairs_added = 0
            for idx, first in enumerate(chosen):
                if pairs_added >= max_pairs:
                    break
                t1 = first.timestamps[0] if first.timestamps else 0.0
                for second in chosen[idx + 1 :]:
                    t2 = second.timestamps[0] if second.timestamps else 0.0
                    if abs(t1 - t2) >= self._dedup_time_gap:
                        pair_text = f'"{first.text}" "{second.text}"'
                        pair_key = f"{primary_site}::{pair_text}"
                        if pair_key not in seen_keys:
                            seen_keys.add(pair_key)
                            queries.append(
                                SearchQuery(
                                    text=pair_text,
                                    site=primary_site,
                                    wave=wave,
                                    lane="pair",
                                    paired=True,
                                )
                            )
                            pairs_added += 1
                            break
            return queries

        # Onda 2+: primeiro janelas ainda NÃO consultadas (prioridade por diversidade),
        # depois consultas relaxadas (sem aspas) e sites secundários.
        unseen_keys = {k.split("::", 1)[1].strip('"') for k in already_queried if "::" in k}
        fresh_pool = sorted(
            [w for w in windows if w.text not in unseen_keys],
            key=lambda w: -(w.distinctiveness + 0.4 * w.confidence),
        )
        relaxed_pool = sorted(
            windows,
            key=lambda w: -(w.distinctiveness + 0.4 * w.confidence),
        )
        ordered_pool = fresh_pool + [w for w in relaxed_pool if w not in fresh_pool]
        for site in sites:
            for win in ordered_pool:
                if len(queries) >= budget:
                    return queries
                q_text = win.text
                q_key = f"{site}::{q_text}"
                if q_key in seen_keys:
                    continue
                seen_keys.add(q_key)
                queries.append(
                    SearchQuery(
                        text=q_text,
                        site=site,
                        wave=wave,
                        lane="relaxed",
                    )
                )
        return queries
