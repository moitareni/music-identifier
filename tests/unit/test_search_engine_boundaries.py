"""Garante via AST a fronteira arquitetural do lyric_search_engine (ADR-005)."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "music_identifier" / "lyric_search_engine"
)

FORBIDDEN_IMPORTS = {
    "torch",
    "faster_whisper",
    "qwen_asr",
    "audio_separator",
    "soundfile",
    "ffmpeg",
    "shazamio",
    "music_identifier.audio_pipeline",
    "music_identifier.transcription",
    "music_identifier.fingerprinting",
}


def test_lyric_search_engine_respects_boundaries() -> None:
    py_files = sorted(ENGINE_DIR.rglob("*.py"))
    assert py_files

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_IMPORTS:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                for forbidden in FORBIDDEN_IMPORTS:
                    if node.module == forbidden or node.module.startswith(f"{forbidden}."):
                        violations.append(f"{path.name}: from {node.module} import ...")

    assert not violations, "Violações de fronteira no lyric_search_engine:\n" + "\n".join(
        violations
    )
