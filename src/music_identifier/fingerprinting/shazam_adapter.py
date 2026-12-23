"""Adapter open-source de fingerprinting via shazamio (com suporte multi-janela)."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from music_identifier.audio_pipeline.separators.bandit_cass import (
    select_fingerprint_windows,
    slice_wav_window,
)
from music_identifier.domain.models import (
    AlignedEvidence,
    ScoredCandidate,
    TrackIdentity,
)
from music_identifier.domain.policies import EvidenceSource
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter

ShazamRecognizeFn = Callable[[str], dict[str, Any]]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _default_shazam_async(audio_path: str) -> dict[str, Any]:
    from shazamio import Shazam

    shazam = Shazam()
    out: Any = await shazam.recognize(audio_path)
    return out if isinstance(out, dict) else {}


def _default_shazam_recognize(audio_path: str) -> dict[str, Any]:
    return asyncio.run(_default_shazam_async(audio_path))


class ShazamFingerprinter:
    """Identificação acústica rápida via shazamio em múltiplas janelas de energia."""

    provider_name: str = "shazam"

    def __init__(
        self,
        recognize_fn: ShazamRecognizeFn | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        window_seconds: float = 10.0,
        max_windows: int = 3,
        cache_ttl_seconds: float = 7 * 86_400.0,
    ) -> None:
        self._recognize_fn = (
            recognize_fn if recognize_fn is not None else _default_shazam_recognize
        )
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            name=self.provider_name,
            failure_threshold=3,
            recovery_timeout_seconds=60.0,
        )
        self._window_seconds = window_seconds
        self._max_windows = max_windows
        self._cache_ttl = cache_ttl_seconds

    def _recognize_clip(self, clip_path: Path) -> dict[str, Any]:
        cache_key = _file_sha256(clip_path)
        if self._cache is not None:
            cached = self._cache.get("fp:shazam", cache_key)
            if isinstance(cached, dict):
                return cached

        self._circuit_breaker.before_call()
        if self._rate_limiter is not None:
            self._rate_limiter.acquire()
        try:
            data = self._recognize_fn(str(clip_path))
        except Exception:
            self._circuit_breaker.record_failure()
            raise
        self._circuit_breaker.record_success()
        if self._cache is not None:
            self._cache.set("fp:shazam", cache_key, data, ttl_seconds=self._cache_ttl)
        return data

    def _prepare_clips(self, audio_path: Path, tmp_dir: Path) -> list[tuple[float, float, Path]]:
        if audio_path.suffix.lower() != ".wav":
            return [(0.0, 0.0, audio_path)]
        try:
            windows = select_fingerprint_windows(
                audio_path,
                window_seconds=self._window_seconds,
                max_windows=self._max_windows,
            )
        except Exception:
            return [(0.0, 0.0, audio_path)]

        if not windows:
            return []
        clips: list[tuple[float, float, Path]] = []
        for idx, (s_t, e_t) in enumerate(windows):
            if idx == 0 and s_t == 0.0 and len(windows) == 1:
                clips.append((s_t, e_t, audio_path))
            else:
                clip_file = tmp_dir / f"win_{idx}.wav"
                slice_wav_window(audio_path, clip_file, s_t, e_t)
                clips.append((s_t, e_t, clip_file))
        return clips

    def identify(self, audio_path: str) -> list[ScoredCandidate]:
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Áudio não encontrado para fingerprinting: {src}")

        identities: dict[str, TrackIdentity] = {}
        hit_counts: dict[str, int] = defaultdict(int)
        has_offset_match: dict[str, bool] = defaultdict(bool)
        evidences_by_key: dict[str, list[AlignedEvidence]] = defaultdict(list)
        urls_by_key: dict[str, set[str]] = defaultdict(set)

        with tempfile.TemporaryDirectory(prefix="music_id_shazam_") as tmp_dir:
            clips = self._prepare_clips(src, Path(tmp_dir))
            for start_s, end_s, clip_path in clips:
                response = self._recognize_clip(clip_path)
                track_data = response.get("track")
                if not isinstance(track_data, dict):
                    continue
                artist = str(track_data.get("subtitle", "")).strip()
                track = str(track_data.get("title", "")).strip()
                if not artist or not track:
                    continue

                identity = TrackIdentity(artist=artist, track=track)
                key = identity.canonical_key
                identities[key] = identity
                hit_counts[key] += 1

                matches = response.get("matches")
                matched_offset = isinstance(matches, list) and len(matches) > 0
                if matched_offset:
                    has_offset_match[key] = True

                url = str(track_data.get("url", "")).strip()
                if url:
                    urls_by_key[key].add(url)

                ev_score = 0.85 if matched_offset else 0.60
                evidences_by_key[key].append(
                    AlignedEvidence(
                        source=EvidenceSource.FINGERPRINT,
                        timestamp_start=start_s,
                        timestamp_end=end_s if end_s > start_s else None,
                        heard_text=f"window [{start_s:.1f}s-{end_s:.1f}s]",
                        matched_lyric=f"{artist} - {track}",
                        score=ev_score,
                        asr_engine=self.provider_name,
                    )
                )

                # Early stopping quando 2 janelas concordam na mesma música
                if hit_counts[key] >= 2:
                    break

        candidates: list[ScoredCandidate] = []
        for key, identity in identities.items():
            hits = hit_counts[key]
            if hits >= 2:
                score = min(0.98, 0.82 + 0.08 * (hits - 1))
            elif has_offset_match[key]:
                score = 0.80
            else:
                score = 0.60
            candidates.append(
                ScoredCandidate(
                    identity=identity,
                    total_score=round(score, 4),
                    corroboration_score=round(min(1.0, 0.5 * hits), 4),
                    distinct_time_regions=hits,
                    providers=(self.provider_name,),
                    evidences=tuple(evidences_by_key[key]),
                    urls=tuple(sorted(urls_by_key[key])),
                )
            )
        candidates.sort(key=lambda c: -c.total_score)
        return candidates
