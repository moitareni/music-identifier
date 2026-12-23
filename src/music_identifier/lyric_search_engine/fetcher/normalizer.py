"""Normalização e limpeza de texto de letras coletadas."""

from __future__ import annotations

import re

_BRACKET_TAG_RE = re.compile(r"^\s*\[[^\]]{1,40}\]\s*$")
_REPEAT_TAG_RE = re.compile(r"\(\s*\d+\s*x\s*\)|\bx\s*\d+\b", re.IGNORECASE)
_CREDIT_LINE_RE = re.compile(
    r"^\s*(?:composi[cç][aã]o|letra\s+e\s+m[uú]sica|enviado\s+por|tradu[cç][aã]o)\s*:",
    re.IGNORECASE,
)
_SPACES_RE = re.compile(r"\s+")


def clean_lyrics_text(raw: str) -> tuple[str, ...]:
    """Remove tags estruturais ([Refrão], (2x)), créditos e linhas vazias."""
    lines: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _BRACKET_TAG_RE.match(line):
            continue
        if _CREDIT_LINE_RE.match(line):
            continue
        line = _REPEAT_TAG_RE.sub("", line)
        line = _SPACES_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
    return tuple(lines)
