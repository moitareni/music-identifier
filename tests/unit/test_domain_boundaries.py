"""Garante via AST que a camada domain/ permanece 100% pura."""

from __future__ import annotations

import ast
from pathlib import Path

DOMAIN_DIR = Path(__file__).resolve().parents[2] / "src" / "music_identifier" / "domain"

FORBIDDEN_TOP_LEVEL_IMPORTS = {
    "os",
    "pathlib",
    "sqlite3",
    "httpx",
    "requests",
    "urllib",
    "subprocess",
    "torch",
    "faster_whisper",
    "qwen_asr",
    "audio_separator",
    "yaml",
    "shazamio",
}


def test_domain_has_no_impure_imports() -> None:
    py_files = sorted(DOMAIN_DIR.glob("*.py"))
    assert py_files, f"Nenhum arquivo encontrado em {DOMAIN_DIR}"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                    violations.append(f"{path.name}: from {node.module} import ...")

    assert not violations, "Imports impuros detectados em domain/:\n" + "\n".join(violations)
