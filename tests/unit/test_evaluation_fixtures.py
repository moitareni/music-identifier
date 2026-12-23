"""Testes de integridade do Golden Dataset e dos modos do benchmark."""

from __future__ import annotations

from pathlib import Path

from evaluation.run_benchmark import (
    BaselineAbstainEvaluator,
    OfflineLyricEvaluator,
    load_fixture,
    load_manifest,
    run_benchmark,
)
from music_identifier.domain.policies import IdentificationStatus

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "evaluation" / "manifest.yaml"
CORPUS = ROOT / "evaluation" / "fixtures" / "offline_corpus.json"


def test_all_fixtures_validate_against_domain_schema() -> None:
    cases = load_manifest(MANIFEST)
    assert len(cases) == 5
    by_id = {}
    for case in cases:
        bundle = load_fixture(MANIFEST.parent, case.fixture)
        assert bundle.segments
        by_id[case.id] = bundle

    assert "qwen3-asr-1.7b" in by_id["show1_bullet_bane_sentir"].engines_used
    assert any(
        "controlar" in seg.text.lower()
        for seg in by_id["show1_bullet_bane_sentir"].segments_by_engine("qwen3-asr-1.7b")
    )
    assert any(seg.words for seg in by_id["show1_whisper_v2_hallucination"].segments)


def test_baseline_benchmark_runs_and_abstains() -> None:
    results, metrics = run_benchmark(MANIFEST, evaluator=BaselineAbstainEvaluator())
    assert metrics.total_cases == 5
    assert metrics.positive_cases == 3
    assert metrics.negative_cases == 2
    assert metrics.abstentions == 5
    assert metrics.false_positives == 0
    assert all(r.status == IdentificationStatus.UNIDENTIFIED for r in results)


def test_offline_benchmark_identifies_bullet_bane_with_zero_fp() -> None:
    evaluator = OfflineLyricEvaluator(CORPUS, thresholds_path=ROOT / "configs" / "thresholds.yaml")
    try:
        results, metrics = run_benchmark(MANIFEST, evaluator=evaluator)
    finally:
        evaluator.close()

    by_id = {r.case_id: r for r in results}
    assert by_id["show2_bullet_bane_sentir"].status == IdentificationStatus.CONFIRMED
    assert by_id["show2_bullet_bane_sentir"].confirmed_hit is True
    assert by_id["show1_bullet_bane_sentir"].top3_hit is True
    assert metrics.false_positives == 0
