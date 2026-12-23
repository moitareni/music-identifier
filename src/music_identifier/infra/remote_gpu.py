"""Cliente ComputeWorker para execução GPU remota via Google Colab CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class ColabWorkerError(RuntimeError):
    """Erro levantado quando um comando do colab CLI falha."""


class ColabWorker:
    """Executa tarefas GPU isoladas em uma sessão Google Colab existente (ADR-003)."""

    worker_name: str = "colab"

    def __init__(
        self,
        session_name: str = "music-identifier",
        remote_root: str = "/content/music_identifier",
        default_timeout: float = 600.0,
        runner_script: Path | None = None,
        command_runner: CommandRunner | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
    ) -> None:
        self.session_name = session_name
        self.remote_root = remote_root.rstrip("/")
        self.default_timeout = default_timeout
        self.runner_script = (
            runner_script
            if runner_script is not None
            else Path(__file__).resolve().parents[3] / "scripts" / "colab_task_runner.py"
        )
        self._run = command_runner if command_runner is not None else subprocess.run
        self._which = which_fn
        self._local_to_remote: dict[str, str] = {}

    def _exec_cli(
        self,
        args: Sequence[str],
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        proc = self._run(
            ["colab", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise ColabWorkerError(
                f"Falha no comando 'colab {' '.join(args)}' (exit {proc.returncode}): {detail}"
            )
        return proc

    def is_available(self) -> bool:
        """Retorna True se o CLI 'colab' estiver no PATH e a sessão estiver ativa."""
        if self._which("colab") is None:
            return False
        proc = self._exec_cli(["status", "-s", self.session_name], check=False)
        return proc.returncode == 0

    def upload(self, local_path: Path | str, remote_path: str) -> None:
        """Envia um arquivo local para a sessão Colab."""
        self._exec_cli(["upload", "-s", self.session_name, str(local_path), remote_path])

    def download(self, remote_path: str, local_path: Path | str) -> None:
        """Baixa um arquivo da sessão Colab para o disco local."""
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._exec_cli(["download", "-s", self.session_name, remote_path, str(target)])

    def run_task(self, task_name: str, payload: dict[str, object]) -> dict[str, object]:
        """Despacha uma tarefa isolada via colab_task_runner.py e retorna o JSON de saída."""
        if not self.runner_script.exists():
            raise FileNotFoundError(
                f"Script remoto não encontrado: {self.runner_script}"
            )

        task_id = f"{task_name}_{uuid.uuid4().hex[:10]}"
        remote_in = f"{self.remote_root}/work/{task_id}_in.json"
        remote_out = f"{self.remote_root}/work/{task_id}_out.json"
        remote_payload: dict[str, object] = dict(payload)
        timeout = float(remote_payload.get("timeout_seconds", self.default_timeout))  # type: ignore[arg-type]

        upload_files = remote_payload.get("upload_files")
        if isinstance(upload_files, dict):
            for local_file, remote_file in upload_files.items():
                self.upload(str(local_file), str(remote_file))

        # Staging automático de audio_path local -> remoto (reutilizando arquivos já enviados)
        raw_audio_path = remote_payload.get("audio_path")
        if isinstance(raw_audio_path, str) and raw_audio_path:
            local_audio = Path(raw_audio_path)
            if local_audio.exists():
                resolved_key = str(local_audio.resolve())
                remote_audio = self._local_to_remote.get(resolved_key)
                if remote_audio is None:
                    suffix = local_audio.suffix or ".wav"
                    remote_audio = f"{self.remote_root}/work/{task_id}_input{suffix}"
                    self.upload(local_audio, remote_audio)
                    self._local_to_remote[resolved_key] = remote_audio
                remote_payload["audio_path"] = remote_audio

        # Staging automático de output_dir local -> remoto
        local_output_dir: Path | None = None
        raw_output_dir = remote_payload.get("output_dir")
        if (
            isinstance(raw_output_dir, str)
            and raw_output_dir
            and not raw_output_dir.startswith("/content/")
        ):
            local_output_dir = Path(raw_output_dir)
            remote_payload["output_dir"] = f"{self.remote_root}/stems/{task_id}"

        with tempfile.TemporaryDirectory(prefix="music_id_colab_") as tmp_dir:
            local_in = Path(tmp_dir) / f"{task_id}_in.json"
            local_out = Path(tmp_dir) / f"{task_id}_out.json"
            local_in.write_text(
                json.dumps(remote_payload, ensure_ascii=False),
                encoding="utf-8",
            )
            self.upload(local_in, remote_in)

            self._exec_cli(
                [
                    "exec",
                    "-s",
                    self.session_name,
                    "-f",
                    str(self.runner_script),
                    "--timeout",
                    str(timeout),
                    "--env",
                    f"TASK_NAME={task_name}",
                    "--env",
                    f"TASK_INPUT={remote_in}",
                    "--env",
                    f"TASK_OUTPUT={remote_out}",
                ]
            )

            self.download(remote_out, local_out)
            raw_result: Any = json.loads(local_out.read_text(encoding="utf-8"))

        if not isinstance(raw_result, dict):
            raise ColabWorkerError(
                f"Saída inesperada da tarefa '{task_name}': esperado dict JSON"
            )

        # Baixa stems gerados para output_dir local e registra mapeamento para reuso sem re-upload
        raw_stems = raw_result.get("stems")
        if local_output_dir is not None and isinstance(raw_stems, list):
            local_output_dir.mkdir(parents=True, exist_ok=True)
            for stem in raw_stems:
                if not isinstance(stem, dict):
                    continue
                remote_stem_path = stem.get("path")
                if isinstance(remote_stem_path, str) and remote_stem_path.startswith("/"):
                    local_stem = local_output_dir / Path(remote_stem_path).name
                    self.download(remote_stem_path, local_stem)
                    self._local_to_remote[str(local_stem.resolve())] = remote_stem_path
                    stem["path"] = str(local_stem)

        download_map: dict[str, str] = {}
        payload_downloads = remote_payload.get("download_files")
        if isinstance(payload_downloads, dict):
            download_map.update({str(k): str(v) for k, v in payload_downloads.items()})
        result_downloads = raw_result.get("download_files")
        if isinstance(result_downloads, dict):
            download_map.update({str(k): str(v) for k, v in result_downloads.items()})

        for remote_file, local_file in download_map.items():
            self.download(remote_file, local_file)

        return raw_result
