"""Testes unitários para carregamento de config e PipelineTelemetry."""

from __future__ import annotations

from pathlib import Path

from music_identifier.domain.policies import LanguageCode
from music_identifier.infra.config import load_config
from music_identifier.infra.telemetry import PipelineTelemetry

ROOT = Path(__file__).resolve().parents[2]


def test_load_default_config() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml", ROOT / "configs" / "thresholds.yaml")
    assert cfg.profile == "balanced"
    assert cfg.languages == [LanguageCode.PT, LanguageCode.EN]
    assert cfg.compute.worker == "colab"
    assert cfg.search.providers["searxng"].enabled is True
    assert cfg.search.providers["local_index"].enabled is True
    assert cfg.search.providers["serper"].enabled is False
    assert cfg.fingerprinting["shazam"].enabled is True
    assert cfg.thresholds.calibrated is False


def test_telemetry_tracks_stages() -> None:
    telemetry = PipelineTelemetry(opaque_id="clip-42")
    with telemetry.track("ingest", blind=True) as details:
        details["channels"] = 1
    with telemetry.track("search", wave=1):
        pass

    assert len(telemetry.timings) == 2
    assert telemetry.timings[0].stage == "ingest"
    assert telemetry.timings[0].details == {"blind": True, "channels": 1}
    summary = telemetry.to_summary_dict()
    assert summary["opaque_id"] == "clip-42"
    assert len(summary["stages"]) == 2
