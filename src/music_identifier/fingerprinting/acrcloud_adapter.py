"""Adapter plugável opcional para ACRCloud HTTP API v1 (music + humming/cover)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from music_identifier.domain.models import (
    AlignedEvidence,
    ScoredCandidate,
    TrackIdentity,
)
from music_identifier.domain.policies import EvidenceSource
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.rate_limit import CircuitBreaker, TokenBucketRateLimiter


def build_acrcloud_signature(
    access_key: str,
    access_secret: str,
    timestamp: int,
    *,
    http_method: str = "POST",
    http_uri: str = "/v1/identify",
    data_type: str = "audio",
    signature_version: str = "1",
) -> str:
    """Calcula a assinatura HMAC-SHA1 oficial da API HTTP v1 do ACRCloud."""
    string_to_sign = "\n".join(
        [http_method, http_uri, access_key, data_type, signature_version, str(timestamp)]
    )
    digest = hmac.new(
        access_secret.encode("ascii"),
        string_to_sign.encode("ascii"),
        digestmod=hashlib.sha1,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


def _extract_artists(entry: dict[str, Any]) -> str:
    raw = entry.get("artists", [])
    if isinstance(raw, list):
        names = [
            str(item.get("name", "")).strip()
            for item in raw
            if isinstance(item, dict) and item.get("name")
        ]
        if names:
            return ", ".join(names)
    return str(entry.get("artist", "")).strip()


class ACRCloudFingerprinter:
    """Adapter opcional para ACRCloud (/v1/identify), desabilitado sem credenciais (ADR-002)."""

    provider_name: str = "acrcloud"

    def __init__(
        self,
        host: str,
        access_key: str,
        access_secret: str,
        client: httpx.Client | None = None,
        cache: SQLiteCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        clock: Callable[[], float] = time.time,
        cache_ttl_seconds: float = 7 * 86_400.0,
    ) -> None:
        self._endpoint = f"https://{host.rstrip('/')}/v1/identify"
        self._access_key = access_key
        self._access_secret = access_secret
        self._client = client if client is not None else httpx.Client(timeout=20.0)
        self._owns_client = client is None
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            name=self.provider_name,
            failure_threshold=3,
            recovery_timeout_seconds=60.0,
        )
        self._clock = clock
        self._cache_ttl = cache_ttl_seconds

    def _parse_response(self, data: dict[str, Any]) -> list[ScoredCandidate]:
        status = data.get("status", {})
        code = status.get("code") if isinstance(status, dict) else None
        # 1001 = No result (não é erro de infra)
        if code == 1001:
            return []
        if code not in (None, 0):
            raise RuntimeError(f"ACRCloud retornou erro status={status}")

        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            return []

        best_by_key: dict[str, ScoredCandidate] = {}

        def _ingest_bucket(bucket_name: str, scale: float) -> None:
            entries = metadata.get(bucket_name, [])
            if not isinstance(entries, list):
                return
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                artist = _extract_artists(entry)
                track = str(entry.get("title", "")).strip()
                if not artist or not track:
                    continue
                raw_score = float(entry.get("score", 0.0))
                norm_score = max(0.0, min(1.0, (raw_score / 100.0) * scale))
                identity = TrackIdentity(artist=artist, track=track)
                ev = AlignedEvidence(
                    source=EvidenceSource.FINGERPRINT,
                    heard_text=f"acrcloud:{bucket_name}",
                    matched_lyric=f"{artist} - {track}",
                    score=round(norm_score, 4),
                    asr_engine=self.provider_name,
                )
                candidate = ScoredCandidate(
                    identity=identity,
                    total_score=round(norm_score, 4),
                    distinct_time_regions=1,
                    providers=(self.provider_name,),
                    evidences=(ev,),
                )
                prev = best_by_key.get(identity.canonical_key)
                if prev is None or candidate.total_score > prev.total_score:
                    best_by_key[identity.canonical_key] = candidate

        _ingest_bucket("music", 1.0)
        _ingest_bucket("humming", 0.85)
        return sorted(best_by_key.values(), key=lambda c: -c.total_score)

    def identify(self, audio_path: str) -> list[ScoredCandidate]:
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Áudio não encontrado para ACRCloud: {src}")
        sample_bytes = src.read_bytes()
        cache_key = hashlib.sha256(sample_bytes).hexdigest()

        if self._cache is not None:
            cached = self._cache.get("fp:acrcloud", cache_key)
            if isinstance(cached, list):
                return [ScoredCandidate.model_validate(item) for item in cached]

        self._circuit_breaker.before_call()
        if self._rate_limiter is not None:
            self._rate_limiter.acquire()

        ts = int(self._clock())
        signature = build_acrcloud_signature(self._access_key, self._access_secret, ts)
        form_data = {
            "access_key": self._access_key,
            "sample_bytes": str(len(sample_bytes)),
            "timestamp": str(ts),
            "signature": signature,
            "data_type": "audio",
            "signature_version": "1",
        }
        try:
            response = self._client.post(
                self._endpoint,
                data=form_data,
                files={"sample": (src.name, sample_bytes, "audio/wav")},
            )
            if response.status_code in {403, 429, 503}:
                self._circuit_breaker.record_failure()
                response.raise_for_status()
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Resposta JSON inesperada do ACRCloud")
            candidates = self._parse_response(data)
        except Exception:
            self._circuit_breaker.record_failure()
            raise

        self._circuit_breaker.record_success()
        if self._cache is not None:
            self._cache.set(
                "fp:acrcloud",
                cache_key,
                [c.model_dump() for c in candidates],
                ttl_seconds=self._cache_ttl,
            )
        return candidates

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
