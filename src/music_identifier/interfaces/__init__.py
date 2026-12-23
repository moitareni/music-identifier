"""Interfaces de entrada do MusicIdentifier (CLI Typer e API FastAPI opcional)."""

from music_identifier.interfaces.api import create_app
from music_identifier.interfaces.cli import app

__all__ = ["app", "create_app"]
