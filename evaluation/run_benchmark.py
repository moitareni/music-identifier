"""Harness de avaliação cega (Golden Dataset) para o MusicIdentifier."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict

from music_identifier.decision.engine import RegimeAwareDecisionEngine
from music_identifier.domain.models import (
    IdentificationResult,
    LyricDocument,
    SearchHit,
    SearchQuery,
    TrackIdentity,
    TranscriptBundle,
    canonicalize_text,
)
from music_identifier.domain.policies import AudioRegime, IdentificationStatus
from music_identifier.infra.cache import SQLiteCache
from music_identifier.infra.config import load_config
from music_identifier.infra.rate_limit import TokenBucketRateLimiter
from music_identifier.lyric_search_engine.engine import LyricSearchEngine
from music_identifier.lyric_search_engine.federation import SearchFederation
from music_identifier.lyric_search_engine.fetcher.composite import CompositeLyricsFetcher
from music_identifier.lyric_search_engine.fetcher.genius_fetcher import GeniusFetcher
from music_identifier.lyric_search_engine.fetcher.letras_fetcher import LetrasMusBrFetcher
from music_identifier.lyric_search_engine.fetcher.vagalume_fetcher import VagalumeFetcher
from music_identifier.lyric_search_engine.phonetic import LanguageProfileRegistry
from music_identifier.lyric_search_engine.providers.local_index_provider import LocalLyricIndex
from music_identifier.lyric_search_engine.providers.searxng_provider import SearXNGProvider


class BenchmarkCase(BaseModel):
    """Definição de um caso rotulado no manifest.yaml."""

    model_config = ConfigDict(frozen=True)

    id: str
    fixture: str
    regime: AudioRegime
    difficulty: str
    expected_artist: str | None = None
    expected_track: str | None = None
    notes: str = ""

    @property
    def is_positive(self) -> bool:
        return bool(self.expected_artist and self.expected_track)

    @property
    def expected_key(self) -> str | None:
        if not self.expected_artist or not self.expected_track:
            return None
        return (
            f"{canonicalize_text(self.expected_artist)}::{canonicalize_text(self.expected_track)}"
        )


class CaseResult(BaseModel):
    """Resultado individual de um caso avaliado."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    regime: AudioRegime
    difficulty: str
    status: IdentificationStatus
    expected_key: str | None
    predicted_key: str | None
    top3_hit: bool
    confirmed_hit: bool
    false_positive: bool
    latency_ms: float
    reason: str


class BenchmarkMetrics(BaseModel):
    """Métricas agregadas do conjunto de avaliação."""

    model_config = ConfigDict(frozen=True)

    total_cases: int
    positive_cases: int
    negative_cases: int
    top1_confirmed_hits: int
    top1_confirmed_accuracy: float
    top3_recall: float
    false_positives: int
    false_positive_rate: float
    abstentions: int
    avg_latency_ms: float


class Evaluator(Protocol):
    """Interface plugável para avaliar um TranscriptBundle."""

    def evaluate(self, bundle: TranscriptBundle, regime: AudioRegime) -> IdentificationResult: ...


class BaselineAbstainEvaluator:
    """Avaliador baseline da Fase 1 (sem motor acoplado)."""

    def evaluate(self, bundle: TranscriptBundle, regime: AudioRegime) -> IdentificationResult:
        return IdentificationResult(
            opaque_id=bundle.opaque_id,
            status=IdentificationStatus.UNIDENTIFIED,
            regime=regime,
            confidence=0.0,
            reason="baseline pré-Fase 2 (nenhum motor de busca/verificação acoplado ainda)",
        )


class _ProfileBoundLocalProvider:
    """Adapta LocalLyricIndex para usar sempre o perfil linguístico no search."""

    provider_name: str = "local_index"

    def __init__(self, index: LocalLyricIndex, registry: LanguageProfileRegistry) -> None:
        self._index = index
        self._registry = registry

    def search(self, query: SearchQuery, max_results: int = 5) -> list[SearchHit]:
        from music_identifier.domain.policies import LanguageCode

        profile = self._registry.get(LanguageCode.AUTO, sample_text=query.text)
        return self._index.search(query, max_results=max_results, profile=profile)


class OfflineLyricEvaluator:
    """Avaliador offline usando LocalLyricIndex populado com fixtures/offline_corpus.json."""

    def __init__(self, corpus_path: Path, thresholds_path: Path | None = None) -> None:
        self._registry = LanguageProfileRegistry()
        self._index = LocalLyricIndex(":memory:")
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
            profile = self._registry.get(
                self._registry.detect(raw_lyrics),
                sample_text=raw_lyrics,
            )
            self._index.index_document(doc, profile)

        cfg = load_config(thresholds_path=thresholds_path or Path("configs/thresholds.yaml"))
        self._decision = RegimeAwareDecisionEngine(cfg.thresholds)
        self._federation = SearchFederation(
            providers=[_ProfileBoundLocalProvider(self._index, self._registry)]
        )
        self._fetcher = CompositeLyricsFetcher(local_index=self._index)
        self._engine = LyricSearchEngine(
            federation=self._federation,
            fetcher=self._fetcher,
            profile_registry=self._registry,
            thresholds=cfg.thresholds,
            should_stop_early=lambda cands: self._decision.is_confirmed(cands),
        )

    def evaluate(self, bundle: TranscriptBundle, regime: AudioRegime) -> IdentificationResult:
        report = self._engine.identify_from_transcript(bundle)
        return self._decision.decide(
            report,
            regime=regime,
            duration_seconds=bundle.duration_seconds,
        )

    def close(self) -> None:
        self._index.close()


class LiveLyricEvaluator:
    """Avaliador live usando SearXNG local + cache SQLite + Índice Local."""

    def __init__(self, config_path: Path, thresholds_path: Path) -> None:
        cfg = load_config(config_path, thresholds_path)
        self._registry = LanguageProfileRegistry()
        self._cache = SQLiteCache(cfg.cache_db)
        self._index = LocalLyricIndex(Path(cfg.cache_db).with_name("lyrics_index.db"))
        sx_cfg = cfg.search.providers["searxng"]
        limiter = TokenBucketRateLimiter(
            rate_per_second=sx_cfg.rate_per_second,
            burst=1,
            jitter_range=(sx_cfg.jitter_min, sx_cfg.jitter_max),
        )
        self._searxng = SearXNGProvider(
            base_url=sx_cfg.base_url or "http://127.0.0.1:8888",
            cache=self._cache,
            rate_limiter=limiter,
        )
        self._decision = RegimeAwareDecisionEngine(cfg.thresholds)
        self._federation = SearchFederation(
            providers=[
                _ProfileBoundLocalProvider(self._index, self._registry),
                self._searxng,
            ],
            provider_weights={"local_index": 0.9, "searxng": 1.0},
        )
        self._fetcher = CompositeLyricsFetcher(
            fetchers=[LetrasMusBrFetcher(), VagalumeFetcher(), GeniusFetcher()],
            cache=self._cache,
            local_index=self._index,
        )
        self._engine = LyricSearchEngine(
            federation=self._federation,
            fetcher=self._fetcher,
            profile_registry=self._registry,
            thresholds=cfg.thresholds,
            should_stop_early=lambda cands: self._decision.is_confirmed(cands),
        )

    def evaluate(self, bundle: TranscriptBundle, regime: AudioRegime) -> IdentificationResult:
        report = self._engine.identify_from_transcript(bundle)
        return self._decision.decide(
            report,
            regime=regime,
            duration_seconds=bundle.duration_seconds,
        )

    def close(self) -> None:
        self._searxng.close()
        self._index.close()
        self._cache.close()


def load_manifest(manifest_path: Path) -> list[BenchmarkCase]:
    """Lê e valida o manifest.yaml."""
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "cases" not in raw:
        raise ValueError(f"manifest inválido em {manifest_path}: esperado chave 'cases'")
    return [BenchmarkCase.model_validate(item) for item in raw["cases"]]


def load_fixture(manifest_dir: Path, fixture_rel_path: str) -> TranscriptBundle:
    """Carrega e valida uma fixture JSON como TranscriptBundle."""
    fixture_path = manifest_dir / fixture_rel_path
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    return TranscriptBundle.model_validate(data)


def _identity_key(identity: TrackIdentity) -> str:
    return identity.canonical_key


def compute_metrics(results: Sequence[CaseResult]) -> BenchmarkMetrics:
    """Calcula métricas agregadas de precisão, recall e abstenção."""
    total = len(results)
    positives = [r for r in results if r.expected_key is not None]
    negatives = [r for r in results if r.expected_key is None]

    top1_hits = sum(1 for r in positives if r.confirmed_hit)
    top3_hits = sum(1 for r in positives if r.top3_hit)
    false_positives = sum(1 for r in results if r.false_positive)
    abstentions = sum(1 for r in results if r.status == IdentificationStatus.UNIDENTIFIED)
    avg_latency = (sum(r.latency_ms for r in results) / total) if total else 0.0

    return BenchmarkMetrics(
        total_cases=total,
        positive_cases=len(positives),
        negative_cases=len(negatives),
        top1_confirmed_hits=top1_hits,
        top1_confirmed_accuracy=(top1_hits / len(positives)) if positives else 0.0,
        top3_recall=(top3_hits / len(positives)) if positives else 0.0,
        false_positives=false_positives,
        false_positive_rate=(false_positives / total) if total else 0.0,
        abstentions=abstentions,
        avg_latency_ms=avg_latency,
    )


def run_benchmark(
    manifest_path: Path,
    evaluator: Evaluator | None = None,
) -> tuple[list[CaseResult], BenchmarkMetrics]:
    """Executa todos os casos do manifest contra o avaliador informado."""
    active_evaluator: Evaluator = evaluator if evaluator is not None else BaselineAbstainEvaluator()
    cases = load_manifest(manifest_path)
    results: list[CaseResult] = []

    for case in cases:
        bundle = load_fixture(manifest_path.parent, case.fixture)
        t0 = time.perf_counter()
        decision = active_evaluator.evaluate(bundle, case.regime)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        predicted_key = (
            _identity_key(decision.top_match.identity) if decision.top_match is not None else None
        )
        candidate_keys = {_identity_key(c.identity) for c in decision.candidates[:3]}
        if predicted_key is not None:
            candidate_keys.add(predicted_key)

        confirmed = decision.status == IdentificationStatus.CONFIRMED
        confirmed_hit = bool(confirmed and case.expected_key and predicted_key == case.expected_key)
        top3_hit = bool(case.expected_key and case.expected_key in candidate_keys)
        false_positive = bool(confirmed and predicted_key != case.expected_key)

        results.append(
            CaseResult(
                case_id=case.id,
                regime=case.regime,
                difficulty=case.difficulty,
                status=decision.status,
                expected_key=case.expected_key,
                predicted_key=predicted_key,
                top3_hit=top3_hit,
                confirmed_hit=confirmed_hit,
                false_positive=false_positive,
                latency_ms=elapsed_ms,
                reason=decision.reason,
            )
        )

    return results, compute_metrics(results)


def format_report(results: Sequence[CaseResult], metrics: BenchmarkMetrics) -> str:
    """Formata tabela legível para stdout."""
    lines = [
        "=== MusicIdentifier — Benchmark Cego (Golden Dataset) ===",
        f"{'Caso':<34} {'Regime':<15} {'Status':<13} {'Top1':<6} {'Top3':<6} {'FP':<4} {'ms':>7}",
        "-" * 94,
    ]
    for r in results:
        lines.append(
            f"{r.case_id:<34} {r.regime.value:<15} {r.status.value:<13} "
            f"{'OK' if r.confirmed_hit else '-':<6} "
            f"{'OK' if r.top3_hit else '-':<6} "
            f"{'SIM' if r.false_positive else '-':<4} "
            f"{r.latency_ms:>7.2f}"
        )
    lines.extend(
        [
            "-" * 94,
            (
                f"Total: {metrics.total_cases} | Positivos: {metrics.positive_cases} | "
                f"Negativos: {metrics.negative_cases} | Abstenções: {metrics.abstentions}"
            ),
            (
                f"Top-1 Confirmed Acc: {metrics.top1_confirmed_accuracy:.1%} "
                f"({metrics.top1_confirmed_hits}/{metrics.positive_cases}) | "
                f"Top-3 Recall: {metrics.top3_recall:.1%} | "
                f"False Positive Rate: {metrics.false_positive_rate:.1%} | "
                f"Latência média: {metrics.avg_latency_ms:.2f}ms"
            ),
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Executa o benchmark cego do MusicIdentifier.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).parent / "manifest.yaml",
        help="Caminho para o manifest.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "baseline", "live"),
        default="offline",
        help="Modo de avaliação: offline (corpus local), baseline (abstenção) ou live (SearXNG).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Salva o relatório detalhado em JSON opcionalmente.",
    )
    args = parser.parse_args()

    evaluator: Evaluator
    closer = None
    if args.mode == "baseline":
        evaluator = BaselineAbstainEvaluator()
    elif args.mode == "live":
        live = LiveLyricEvaluator(Path("configs/default.yaml"), Path("configs/thresholds.yaml"))
        evaluator = live
        closer = live.close
    else:
        corpus = args.manifest.parent / "fixtures" / "offline_corpus.json"
        offline = OfflineLyricEvaluator(corpus)
        evaluator = offline
        closer = offline.close

    try:
        results, metrics = run_benchmark(args.manifest, evaluator=evaluator)
    finally:
        if closer is not None:
            closer()

    print(format_report(results, metrics))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": args.mode,
            "metrics": metrics.model_dump(),
            "results": [r.model_dump() for r in results],
        }
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
