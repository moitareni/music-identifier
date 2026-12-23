"""Adapters de separação vocal e CASS para o Deep Path e Fast Path."""

from music_identifier.audio_pipeline.separators.bandit_cass import (
    BandItCASSSeparator,
    select_fingerprint_windows,
    slice_wav_window,
)
from music_identifier.audio_pipeline.separators.bs_roformer import BSRoFormerEnsembleSeparator
from music_identifier.audio_pipeline.separators.mel_roformer import MelBandRoFormerSeparator

__all__ = [
    "BSRoFormerEnsembleSeparator",
    "BandItCASSSeparator",
    "MelBandRoFormerSeparator",
    "select_fingerprint_windows",
    "slice_wav_window",
]
