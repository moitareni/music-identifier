"""Pipeline de áudio (ingestão blind, triagem, segmentação RMS e separadores)."""

from music_identifier.audio_pipeline.ingest import (
    BlindAudioIngestor,
    read_wav_duration,
    to_mono_16k,
)
from music_identifier.audio_pipeline.segmentation import SingingAwareSegmenter
from music_identifier.audio_pipeline.separators import (
    BandItCASSSeparator,
    BSRoFormerEnsembleSeparator,
    MelBandRoFormerSeparator,
    select_fingerprint_windows,
    slice_wav_window,
)
from music_identifier.audio_pipeline.triage import AudioTriager, compute_frame_rms_db

__all__ = [
    "AudioTriager",
    "BSRoFormerEnsembleSeparator",
    "BandItCASSSeparator",
    "BlindAudioIngestor",
    "MelBandRoFormerSeparator",
    "SingingAwareSegmenter",
    "compute_frame_rms_db",
    "read_wav_duration",
    "select_fingerprint_windows",
    "slice_wav_window",
    "to_mono_16k",
]
