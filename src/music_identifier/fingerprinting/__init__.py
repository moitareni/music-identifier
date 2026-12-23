"""Fast Path acústico: fingerprinting plugável (shazamio / ACRCloud) e FastPathRunner."""

from music_identifier.fingerprinting.acrcloud_adapter import (
    ACRCloudFingerprinter,
    build_acrcloud_signature,
)
from music_identifier.fingerprinting.fast_path import FastPathOutcome, FastPathRunner
from music_identifier.fingerprinting.preview_tiebreaker import (
    ITunesPreviewProvider,
    PreviewTiebreaker,
)
from music_identifier.fingerprinting.shazam_adapter import ShazamFingerprinter

__all__ = [
    "ACRCloudFingerprinter",
    "FastPathOutcome",
    "FastPathRunner",
    "ITunesPreviewProvider",
    "PreviewTiebreaker",
    "ShazamFingerprinter",
    "build_acrcloud_signature",
]
