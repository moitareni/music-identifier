"""Testes unitários de calibração Risco-Cobertura, LocalGPUWorker e PreviewTiebreaker."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx

from music_identifier.decision.calibration import (
    CalibrationSample,
    ThresholdCalibrator,
    save_thresholds_yaml,
)
from music_identifier.domain.models import ScoredCandidate, TrackIdentity
from music_identifier.domain.policies import AudioRegime, ThresholdConfig
from music_identifier.fingerprinting.preview_tiebreaker import (
    ITunesPreviewProvider,
    PreviewTiebreaker,
)
from music_identifier.infra.local_gpu import LocalGPUWorker


def test_threshold_calibrator_selects_safe_threshold_and_saves_yaml(tmp_path: Path) -> None:
    id_a = TrackIdentity(artist="Bullet Bane", track="Sentir")
    id_b = TrackIdentity(artist="Outro", track="Distrator")

    samples = [
        CalibrationSample(
            case_id="pos1",
            regime=AudioRegime.LONG_LIVE,
            expected_key=id_a.canonical_key,
            candidates=(
                ScoredCandidate(identity=id_a, total_score=0.84, distinct_time_regions=3),
                ScoredCandidate(identity=id_b, total_score=0.30, distinct_time_regions=1),
            ),
        ),
        CalibrationSample(
            case_id="neg1",
            regime=AudioRegime.LONG_LIVE,
            expected_key=None,
            candidates=(
                ScoredCandidate(identity=id_b, total_score=0.60, distinct_time_regions=2),
            ),
        ),
    ]
    report = ThresholdCalibrator().calibrate(samples, min_samples_for_calibrated=2)
    assert report.samples_evaluated == 2
    assert report.false_positives == 0
    assert report.selected_precision == 1.0
    assert report.recommended.long_confirmed_score >= 0.62
    assert report.recommended.calibrated is True

    out_yaml = tmp_path / "thresholds.yaml"
    save_thresholds_yaml(report.recommended, out_yaml)
    assert out_yaml.exists()
    content = out_yaml.read_text(encoding="utf-8")
    assert "long_confirmed_score" in content
    loaded = ThresholdConfig.model_validate(
        __import__("yaml").safe_load(content)
    )
    assert loaded.calibrated is True


def test_local_gpu_worker_availability_and_run_task(tmp_path: Path) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text("# stub\n", encoding="utf-8")
    seen_env: dict[str, str] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="NVIDIA RTX 4090\n", stderr="")
        env = kwargs["env"]
        seen_env.update({k: env[k] for k in ("TASK_NAME", "TASK_INPUT", "TASK_OUTPUT")})
        Path(env["TASK_OUTPUT"]).write_text(json.dumps({"ok": True}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    worker = LocalGPUWorker(
        runner_script=runner,
        command_runner=fake_run,
        which_fn=lambda _: "nvidia-smi.exe",
    )
    assert worker.is_available() is True
    out = worker.run_task("separate_vocals", {"audio_path": "mix.wav"})
    assert out == {"ok": True}
    assert seen_env["TASK_NAME"] == "separate_vocals"


def test_preview_tiebreaker_reranks_candidates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        term = request.url.params.get("term", "")
        if "Certa" in term:
            return httpx.Response(
                200,
                json={"results": [{"previewUrl": "https://audio.example/certa.m4a"}]},
            )
        return httpx.Response(
            200,
            json={"results": [{"previewUrl": "https://audio.example/errada.m4a"}]},
        )

    c_wrong = ScoredCandidate(
        identity=TrackIdentity(artist="X", track="Errada"),
        total_score=0.62,
        distinct_time_regions=1,
    )
    c_right = ScoredCandidate(
        identity=TrackIdentity(artist="Y", track="Certa"),
        total_score=0.60,
        distinct_time_regions=1,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        tb = PreviewTiebreaker(
            preview_provider=ITunesPreviewProvider(client=client),
            similarity_fn=lambda _q, url: 0.90 if "certa" in url else 0.10,
        )
        reranked = tb.rerank("query.wav", [c_wrong, c_right])
    assert reranked[0].identity.track == "Certa"
    assert reranked[0].total_score > reranked[1].total_score
