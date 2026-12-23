"""Testes determinísticos do ColabWorker usando CommandRunner fake (sem alocar VM)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from music_identifier.infra.remote_gpu import ColabWorker


def test_colab_worker_is_available_and_run_task(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    runner_script = tmp_path / "fake_runner.py"
    runner_script.write_text("# fake\n", encoding="utf-8")

    local_audio = tmp_path / "mix.wav"
    local_audio.write_bytes(b"WAV")
    downloaded_stem = tmp_path / "stem.wav"

    def fake_run(
        cmd: list[str],
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        **_: Any,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "download" and cmd[4].endswith("_out.json"):
            out_path = Path(cmd[5])
            out_path.write_text(
                json.dumps(
                    {
                        "stems": [
                            {
                                "kind": "vocals",
                                "path": "/content/music_identifier/stems/v.wav",
                                "sample_rate": 16000,
                                "model_name": "vocals_mel_band_roformer.ckpt",
                            }
                        ],
                        "download_files": {
                            "/content/music_identifier/stems/v.wav": str(downloaded_stem)
                        },
                    }
                ),
                encoding="utf-8",
            )
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(b"STEM")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    worker = ColabWorker(
        session_name="music-id-test",
        runner_script=runner_script,
        command_runner=fake_run,
        which_fn=lambda _: "colab.exe",
    )
    assert worker.is_available() is True

    result = worker.run_task(
        "separate_vocals",
        {
            "audio_path": "/content/mix.wav",
            "upload_files": {str(local_audio): "/content/mix.wav"},
        },
    )
    assert result["stems"]
    assert downloaded_stem.read_bytes() == b"STEM"

    exec_calls = [c for c in calls if c[1] == "exec"]
    assert len(exec_calls) == 1
    exec_cmd = exec_calls[0]
    assert "-s" in exec_cmd and "music-id-test" in exec_cmd
    assert "-f" in exec_cmd and str(runner_script) in exec_cmd
    assert "--timeout" in exec_cmd
    assert any(arg.startswith("TASK_NAME=separate_vocals") for arg in exec_cmd)


def test_colab_worker_unavailable_without_cli() -> None:
    worker = ColabWorker(which_fn=lambda _: None)
    assert worker.is_available() is False


def test_colab_worker_auto_stages_local_paths_and_reuses_remote_stem(tmp_path: Path) -> None:
    runner_script = tmp_path / "fake_runner.py"
    runner_script.write_text("# fake\n", encoding="utf-8")
    local_mix = tmp_path / "mix.wav"
    local_mix.write_bytes(b"MIX")
    local_stems_dir = tmp_path / "stems_out"
    uploaded_audio_calls: list[str] = []

    def fake_run(
        cmd: list[str],
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        **_: Any,
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "upload" and cmd[4].endswith(".wav"):
            uploaded_audio_calls.append(cmd[5])
        elif cmd[1] == "download" and cmd[4].endswith("_out.json"):
            out_path = Path(cmd[5])
            if "separate_vocals" in cmd[4]:
                out_path.write_text(
                    json.dumps(
                        {
                            "stems": [
                                {
                                    "kind": "vocals",
                                    "path": "/content/music_identifier/stems/vocal_16k.wav",
                                    "sample_rate": 16000,
                                    "model_name": "vocals_mel_band_roformer.ckpt",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                out_path.write_text(json.dumps({"segments": []}), encoding="utf-8")
        elif cmd[1] == "download":
            Path(cmd[5]).write_bytes(b"VOCAL16K")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    worker = ColabWorker(
        session_name="s-stage",
        runner_script=runner_script,
        command_runner=fake_run,
        which_fn=lambda _: "colab.exe",
    )
    sep_res = worker.run_task(
        "separate_vocals",
        {"audio_path": str(local_mix), "output_dir": str(local_stems_dir)},
    )
    stems = sep_res["stems"]
    assert isinstance(stems, list)
    local_stem_path = Path(stems[0]["path"])
    assert local_stem_path.exists()
    assert local_stem_path.read_bytes() == b"VOCAL16K"
    assert len(uploaded_audio_calls) == 1

    # Segunda tarefa usando o stem baixado deve reutilizar o caminho remoto sem novo upload
    worker.run_task("transcribe_whisper", {"audio_path": str(local_stem_path)})
    assert len(uploaded_audio_calls) == 1
