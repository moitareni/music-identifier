"""Testes da factory de composição e da CLI `music-id`."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from music_identifier.infra.config import AppConfig, ComputeConfig, load_config
from music_identifier.interfaces.cli import app
from music_identifier.orchestration.factory import build_orchestrator

ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_factory_switches_worker_by_config() -> None:
    base = load_config(ROOT / "configs" / "default.yaml", ROOT / "configs" / "thresholds.yaml")
    with build_orchestrator(base, mode="offline") as ctx_colab:
        assert ctx_colab.worker.worker_name == "colab"

    local_cfg = AppConfig.model_validate(
        {
            **base.model_dump(),
            "compute": ComputeConfig(worker="local").model_dump(),
        }
    )
    with build_orchestrator(local_cfg, mode="offline") as ctx_local:
        assert ctx_local.worker.worker_name == "local"


def test_cli_help_and_search_transcript_offline() -> None:
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "identify" in res_help.stdout
    assert "doctor" in res_help.stdout

    res_search = runner.invoke(
        app,
        [
            "search-transcript",
            str(ROOT / "evaluation" / "fixtures" / "show2_bullet_bane_sentir.json"),
            "--mode",
            "offline",
            "--corpus",
            str(ROOT / "evaluation" / "fixtures" / "offline_corpus.json"),
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--thresholds",
            str(ROOT / "configs" / "thresholds.yaml"),
            "--json",
        ],
    )
    assert res_search.exit_code == 0
    payload = json.loads(res_search.stdout)
    assert payload["status"] == "confirmed"
    assert payload["top_match"]["identity"]["track"] == "Sentir"


def test_cli_doctor_and_calibrate() -> None:
    res_doc = runner.invoke(
        app,
        [
            "doctor",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--thresholds",
            str(ROOT / "configs" / "thresholds.yaml"),
        ],
    )
    assert res_doc.exit_code == 0
    assert "FFmpeg" in res_doc.stdout

    res_cal = runner.invoke(
        app,
        [
            "calibrate",
            "--manifest",
            str(ROOT / "evaluation" / "manifest.yaml"),
            "--corpus",
            str(ROOT / "evaluation" / "fixtures" / "offline_corpus.json"),
            "--thresholds",
            str(ROOT / "configs" / "thresholds.yaml"),
        ],
    )
    assert res_cal.exit_code == 0
    assert "Recomendado:" in res_cal.stdout
