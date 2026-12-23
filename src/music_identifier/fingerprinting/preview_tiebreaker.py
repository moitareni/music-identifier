"""Desempate acústico opcional por preview de 30s (Stage 3.5)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence

import httpx

from music_identifier.audio_pipeline.triage import compute_frame_rms_db
from music_identifier.domain.models import AlignedEvidence, ScoredCandidate
from music_identifier.domain.policies import EvidenceSource

logger = logging.getLogger("music_identifier.preview")

SimilarityFn = Callable[[str, str], float]


def _envelope_similarity(query_wav: str, preview_wav: str) -> float:
    """Similaridade leve de envelope RMS normalizado (stdlib pura; plugável por Croma/DTW)."""
    q_db, _ = compute_frame_rms_db(query_wav, frame_ms=200)
    p_db, _ = compute_frame_rms_db(preview_wav, frame_ms=200)
    if len(q_db) < 4 or len(p_db) < 4:
        return 0.0

    def _norm(vals: list[float]) -> list[float]:
        mean = sum(vals) / len(vals)
        centered = [v - mean for v in vals]
        denom = math.sqrt(sum(c * c for c in centered))
        if denom <= 1e-9:
            return [0.0 for _ in centered]
        return [c / denom for c in centered]

    qn = _norm(q_db)
    pn = _norm(p_db)
    if len(qn) <= len(pn):
        short, long_ = qn, pn
    else:
        short, long_ = pn, qn

    win = len(short)
    best = 0.0
    for offset in range(0, len(long_) - win + 1):
        dot = sum(short[i] * long_[offset + i] for i in range(win))
        if dot > best:
            best = dot
    return max(0.0, min(1.0, best))


class ITunesPreviewProvider:
    """Busca URL de preview de 30s via API pública gratuita do iTunes Search."""

    _ENDPOINT = "https://itunes.apple.com/search"

    def __init__(self, client: httpx.Client | None = None, timeout_seconds: float = 15.0) -> None:
        self._client = client if client is not None else httpx.Client(timeout=timeout_seconds)
        self._owns_client = client is None

    def find_preview_url(self, artist: str, track: str) -> str | None:
        response = self._client.get(
            self._ENDPOINT,
            params={
                "term": f"{artist} {track}",
                "media": "music",
                "entity": "song",
                "limit": 3,
            },
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return None
        for item in data.get("results", []):
            if not isinstance(item, dict):
                continue
            url = item.get("previewUrl")
            if isinstance(url, str) and url.startswith("http"):
                return url
        return None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class PreviewTiebreaker:
    """Desempata Top-3 candidatos em zona de incerteza usando similaridade com previews."""

    def __init__(
        self,
        preview_provider: ITunesPreviewProvider | None = None,
        similarity_fn: SimilarityFn | None = None,
        max_bonus: float = 0.18,
    ) -> None:
        self._preview_provider = preview_provider or ITunesPreviewProvider()
        self._similarity_fn = similarity_fn or _envelope_similarity
        self._max_bonus = max_bonus

    def rerank(
        self,
        audio_path: str,
        candidates: Sequence[ScoredCandidate],
        *,
        max_candidates: int = 3,
    ) -> tuple[ScoredCandidate, ...]:
        """Reordena até Top-3 candidatos aplicando bônus conservador por similaridade acústica."""
        if len(candidates) <= 1:
            return tuple(candidates)

        head = list(candidates[:max_candidates])
        tail = list(candidates[max_candidates:])
        reranked: list[ScoredCandidate] = []

        for cand in head:
            try:
                preview_url = self._preview_provider.find_preview_url(
                    cand.identity.artist,
                    cand.identity.track,
                )
            except Exception as exc:
                logger.warning("Falha ao buscar preview para %s: %s", cand.identity.track, exc)
                preview_url = None

            if not preview_url:
                reranked.append(cand)
                continue

            try:
                sim = max(0.0, min(1.0, self._similarity_fn(audio_path, preview_url)))
            except Exception as exc:
                logger.warning("Falha ao comparar preview %s: %s", preview_url, exc)
                reranked.append(cand)
                continue

            bonus = round(self._max_bonus * sim, 4)
            evidence = AlignedEvidence(
                source=EvidenceSource.FINGERPRINT,
                heard_text="preview_tiebreaker",
                matched_lyric=preview_url,
                score=round(sim, 4),
                asr_engine="preview_tiebreaker",
            )
            reranked.append(
                cand.model_copy(
                    update={
                        "total_score": round(min(1.0, cand.total_score + bonus), 4),
                        "evidences": tuple([*cand.evidences, evidence][:12]),
                    }
                )
            )

        reranked.sort(key=lambda c: -c.total_score)
        return tuple([*reranked, *tail])
