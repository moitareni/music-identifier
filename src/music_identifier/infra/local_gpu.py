"""ComputeWorker para execução em GPU local NVIDIA (ADR-003)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class LocalGPUWorkerError(RuntimeError):
    """Erro levantado quando um worker GPU local falha."""


class LocalGPUWorker:
    """Executa scripts/colab_task_runner.py localmente em subprocesso Python isolado."""

    worker_name: str = "local"

    def __init__(
        self,
        runner_script: Path | None = None,
        command_runner: CommandRunner | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        python_executable: str = sys.executable,
    ) -> None:
        self.runner_script = (
            runner_script
            if runner_script is not None
            else Path(__file__).resolve().parents[3] / "scripts" / "colab_task_runner.py"
        )
        self._run = command_runner if command_runner is not None else subprocess.run
        self._which = which_fn
        self._python = python_executable

    def is_available(self) -> bool:
        """Retorna True se nvidia-smi estiver disponível e responder com exit 0."""
        if self._which("nvidia-smi") is None:
            return False
        proc = self._run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and bool((proc.stdout or "").strip())

    def run_task(self, task_name: str, payload: dict[str, object]) -> dict[str, object]:
        """Executa uma tarefa GPU isolada localmente via colab_task_runner.py."""
        if not self.runner_script.exists():
            raise FileNotFoundError(f"Script runner não encontrado: {self.runner_script}")

        with tempfile.TemporaryDirectory(prefix="music_id_local_gpu_") as tmp_dir:
            in_file = Path(tmp_dir) / f"{task_name}_in.json"
            out_file = Path(tmp_dir) / f"{task_name}_out.json"
            in_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            env = {
                **os.environ,
                "TASK_NAME": task_name,
                "TASK_INPUT": str(in_file),
                "TASK_OUTPUT": str(out_file),
            }
            proc = self._run(
                [self._python, str(self.runner_script)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise LocalGPUWorkerError(
                    f"Tarefa local '{task_name}' falhou (exit {proc.returncode}): {detail}"
                )
            if not out_file.exists():
                raise LocalGPUWorkerError(
                    f"Tarefa local '{task_name}' terminou sem gerar arquivo de saída."
                )

            raw: Any = json.loads(out_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise LocalGPUWorkerError(
                    f"Saída inesperada da tarefa local '{task_name}': esperado dict JSON"
                )
            return raw
