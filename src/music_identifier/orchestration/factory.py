"""Factory de composição do MusicIdentifier a partir de AppConfig."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from music_identifier.audio_pipeline.separators import (
    BandItCASSSeparator,
    BSRoFormerEnsembleSeparator,
    MelBandRoFormerSeparator,
)
from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import LyricDocument, SearchHit, SearchQuery, TrackIdentity
from music_identifier.domain.policies import LanguageCode
from music_identifier.domain.ports import (
    ComputeWorker,
    Fingerprinter,
    LyricsFetcher,
    SearchProvider,
)
from music_identifier.fingerprinting.acrcloud_adapter import ACRCloudFingerprinter
from music_identifier.fingerprinting.fast_path import FastPathRunner
from music_identifier.fingerprinting.shazam_adapter import ShazamFingerprinter
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.config import AppConfig
from music_identifier.infra.local_gpu import LocalGPUWorker
from music_identifier.infra.rate_limit import TokenBucketRateLimiter
from music_identifier.infra.remote_gpu import ColabWorker
from music_identifier.lyric_search_engine.engine import LyricSearchEngine
from music_identifier.lyric_search_engine.federation import SearchFederation
from music_identifier.lyric_search_engine.fetcher.composite import CompositeLyricsFetcher
from music_identifier.lyric_search_engine.fetcher.genius_fetcher import GeniusFetcher
from music_identifier.lyric_search_engine.fetcher.letras_fetcher import LetrasMusBrFetcher
from music_identifier.lyric_search_engine.fetcher.vagalume_fetcher import VagalumeFetcher
from music_identifier.lyric_search_engine.phonetic import LanguageProfileRegistry
from music_identifier.lyric_search_engine.providers.brave_provider import BraveSearchProvider
from music_identifier.lyric_search_engine.providers.genius_provider import GeniusProvider
from music_identifier.lyric_search_engine.providers.local_index_provider import LocalLyricIndex
from music_identifier.lyric_search_engine.providers.searxng_provider import SearXNGProvider
from music_identifier.lyric_search_engine.providers.serper_provider import SerperProvider
from music_identifier.lyric_search_engine.providers.vagalume_provider import VagalumeProvider
from music_identifier.orchestration.pipeline import IdentificationOrchestrator
from music_identifier.transcription.fuser import DualASRCommittee
from music_identifier.transcription.qwen_asr_adapter import QwenASRTranscriber
from music_identifier.transcription.whisper_adapter import WhisperTranscriber


class _BoundLocalIndexProvider:
    """Adapter leve ligando LocalLyricIndex ao LanguageProfileRegistry."""

    provider_name: str = "local_index"

    def __init__(self, index: LocalLyricIndex, registry: LanguageProfileRegistry) -> None:
        self._index = index
        self._registry = registry

    def search(self, query: SearchQuery, max_results: int = 5) -> list[SearchHit]:
        profile = self._registry.get(LanguageCode.AUTO, sample_text=query.text)
        return self._index.search(query, max_results=max_results, profile=profile)


@dataclass
class RuntimeContext:
    """Mantém o orquestrador, motores e recursos fecháveis em um único contexto."""

    orchestrator: IdentificationOrchestrator
    lyric_engine: LyricSearchEngine
    decision_engine: RegimeAwareDecisionEngine
    worker: ComputeWorker
    cache: SQLiteCache
    local_index: LocalLyricIndex
    _closables: list[Any] = field(default_factory=list)

    def close(self) -> None:
        for obj in self._closables:
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                close_fn()
        self.local_index.close()
        self.cache.close()

    def __enter__(self) -> RuntimeContext:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _build_worker(config: AppConfig) -> ComputeWorker:
    if config.compute.worker == "local":
        return LocalGPUWorker()
    return ColabWorker(session_name=config.compute.colab_session)


def _populate_offline_corpus(
    index: LocalLyricIndex,
    registry: LanguageProfileRegistry,
    corpus_path: Path,
) -> None:
    items = json.loads(corpus_path.read_text(encoding="utf-8"))
    for item in items:
        raw_lyrics = str(item["lyrics"])
        lines = tuple(line.strip() for line in raw_lyrics.splitlines() if line.strip())
        doc = LyricDocument(
            identity=TrackIdentity(artist=item["artist"], track=item["track"]),
            source=item.get("source", "offline_fixture"),
            url=item.get("url"),
            raw_lyrics=raw_lyrics,
            cleaned_lines=lines,
        )
        profile = registry.get(registry.detect(raw_lyrics), sample_text=raw_lyrics)
        index.index_document(doc, profile)


def build_orchestrator(
    config: AppConfig,
    *,
    mode: Literal["live", "offline"] = "live",
    offline_corpus_path: Path | None = None,
) -> RuntimeContext:
    """Compõe todas as camadas do MusicIdentifier de acordo com AppConfig e modo."""
    registry = LanguageProfileRegistry()
    cache = SQLiteCache(":memory:" if mode == "offline" else config.cache_db)
    local_index = LocalLyricIndex(
        ":memory:" if mode == "offline" else Path(config.cache_db).with_name("lyrics_index.db")
    )
    closables: list[Any] = []

    if mode == "offline" and offline_corpus_path is not None and offline_corpus_path.exists():
        _populate_offline_corpus(local_index, registry, offline_corpus_path)

    providers: list[SearchProvider] = []
    weights: dict[str, float] = {}

    if mode == "offline":
        providers.append(_BoundLocalIndexProvider(local_index, registry))
        weights["local_index"] = 1.0
    else:
        p_cfgs = config.search.providers
        if p_cfgs.get("local_index") and p_cfgs["local_index"].enabled:
            providers.append(_BoundLocalIndexProvider(local_index, registry))
            weights["local_index"] = 0.9

        sx_cfg = p_cfgs.get("searxng")
        if sx_cfg and sx_cfg.enabled:
            sx = SearXNGProvider(
                base_url=sx_cfg.base_url or "http://127.0.0.1:8888",
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(
                    rate_per_second=sx_cfg.rate_per_second,
                    jitter_range=(sx_cfg.jitter_min, sx_cfg.jitter_max),
                ),
            )
            providers.append(sx)
            weights["searxng"] = 1.0
            closables.append(sx)

        vg_cfg = p_cfgs.get("vagalume")
        if vg_cfg and vg_cfg.enabled:
            vg = VagalumeProvider(
                api_key=os.environ.get("MUSIC_ID_VAGALUME_KEY"),
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(rate_per_second=vg_cfg.rate_per_second),
            )
            providers.append(vg)
            weights["vagalume"] = 0.95
            closables.append(vg)

        gn_cfg = p_cfgs.get("genius")
        gn_token = os.environ.get("MUSIC_ID_GENIUS_TOKEN")
        if gn_cfg and gn_cfg.enabled and gn_token:
            gn = GeniusProvider(
                access_token=gn_token,
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(rate_per_second=gn_cfg.rate_per_second),
            )
            providers.append(gn)
            weights["genius"] = 0.95
            closables.append(gn)

        sp_cfg = p_cfgs.get("serper")
        sp_key = os.environ.get("MUSIC_ID_SERPER_KEY")
        if sp_cfg and sp_cfg.enabled and sp_key:
            sp = SerperProvider(
                api_key=sp_key,
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(rate_per_second=sp_cfg.rate_per_second),
            )
            providers.append(sp)
            weights["serper"] = 1.0
            closables.append(sp)

        br_cfg = p_cfgs.get("brave")
        br_key = os.environ.get("MUSIC_ID_BRAVE_KEY")
        if br_cfg and br_cfg.enabled and br_key:
            br = BraveSearchProvider(
                api_key=br_key,
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(rate_per_second=br_cfg.rate_per_second),
            )
            providers.append(br)
            weights["brave"] = 1.0
            closables.append(br)

    fetchers: list[LyricsFetcher] = []
    if mode == "live":
        letras_f = LetrasMusBrFetcher()
        vag_f = VagalumeFetcher()
        gen_f = GeniusFetcher()
        fetchers = [letras_f, vag_f, gen_f]
        closables.extend(fetchers)

    decision_engine = RegimeAwareDecisionEngine(config.thresholds)
    lyric_engine = LyricSearchEngine(
        federation=SearchFederation(providers=providers, provider_weights=weights),
        fetcher=CompositeLyricsFetcher(
            fetchers=fetchers,
            cache=cache if mode == "live" else None,
            local_index=local_index,
        ),
        profile_registry=registry,
        thresholds=config.thresholds,
        should_stop_early=lambda cands: decision_engine.is_confirmed(cands),
    )

    worker = _build_worker(config)
    fingerprinters: list[Fingerprinter] = []
    if mode == "live":
        shz_cfg = config.fingerprinting.get("shazam")
        if shz_cfg and shz_cfg.enabled:
            fingerprinters.append(
                ShazamFingerprinter(
                    cache=cache,
                    rate_limiter=TokenBucketRateLimiter(rate_per_second=shz_cfg.rate_per_second),
                )
            )
        acr_cfg = config.fingerprinting.get("acrcloud")
        acr_host = os.environ.get("MUSIC_ID_ACRCLOUD_HOST")
        acr_key = os.environ.get("MUSIC_ID_ACRCLOUD_KEY")
        acr_secret = os.environ.get("MUSIC_ID_ACRCLOUD_SECRET")
        if acr_cfg and acr_cfg.enabled and acr_host and acr_key and acr_secret:
            acr = ACRCloudFingerprinter(
                host=acr_host,
                access_key=acr_key,
                access_secret=acr_secret,
                cache=cache,
                rate_limiter=TokenBucketRateLimiter(rate_per_second=acr_cfg.rate_per_second),
            )
            fingerprinters.append(acr)
            closables.append(acr)

    fast_path = FastPathRunner(
        fingerprinters=fingerprinters,
        cass_separator=BandItCASSSeparator(worker),
    )
    deep_asr = DualASRCommittee(
        primary_separator=MelBandRoFormerSeparator(worker),
        fallback_separator=BSRoFormerEnsembleSeparator(worker),
        whisper=WhisperTranscriber(worker),
        qwen=QwenASRTranscriber(worker),
    )
    orchestrator = IdentificationOrchestrator(
        decision_engine=decision_engine,
        fast_path=fast_path,
        deep_asr=deep_asr,
        lyric_engine=lyric_engine,
    )
    return RuntimeContext(
        orchestrator=orchestrator,
        lyric_engine=lyric_engine,
        decision_engine=decision_engine,
        worker=worker,
        cache=cache,
        local_index=local_index,
        _closables=closables,
    )
