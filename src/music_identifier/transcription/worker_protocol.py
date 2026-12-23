"""Protocolo de execução de workers Python isolados por subprocesso."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class WorkerTaskRequest(BaseModel):
    """Requisição serializável enviada a um subprocesso ASR/separação isolado."""

    model_config = ConfigDict(frozen=True)

    task_name: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class WorkerTaskResponse(BaseModel):
    """Resposta serializável retornada por um subprocesso isolado."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def run_isolated_python_worker(
    script_source: str,
    payload: dict[str, Any],
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Executa código Python em subprocesso separado trocando JSON via diretório temporário."""
    with tempfile.TemporaryDirectory(prefix="music_id_worker_") as tmp_dir:
        in_file = Path(tmp_dir) / "input.json"
        out_file = Path(tmp_dir) / "output.json"
        in_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-c", script_source, str(in_file), str(out_file)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Worker isolado falhou (exit {proc.returncode}): {detail}")
        if not out_file.exists():
            raise RuntimeError("Worker isolado terminou sem gerar output.json")

        raw: Any = json.loads(out_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise RuntimeError("Worker isolado retornou JSON não-objeto")
        return raw
