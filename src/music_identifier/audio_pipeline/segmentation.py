"""Segmentação vocal guiada por energia RMS no stem isolado (Singing-Aware)."""

from __future__ import annotations

from pathlib import Path

from music_identifier.audio_pipeline.triage import compute_frame_rms_db


class SingingAwareSegmenter:
    """Segmenta trechos cantados via envelope RMS do stem puro (sem VAD genérico)."""

    def __init__(
        self,
        frame_ms: int = 50,
        floor_margin_db: float = 6.0,
        dynamic_range_db: float = 28.0,
        padding_seconds: float = 0.4,
        merge_gap_seconds: float = 1.2,
        min_segment_seconds: float = 1.0,
        max_segment_seconds: float = 22.0,
    ) -> None:
        self._frame_ms = frame_ms
        self._floor_margin_db = floor_margin_db
        self._dynamic_range_db = dynamic_range_db
        self._padding = padding_seconds
        self._merge_gap = merge_gap_seconds
        self._min_segment = min_segment_seconds
        self._max_segment = max_segment_seconds

    def _split_long_segment(
        self,
        start_idx: int,
        end_idx: int,
        db_values: list[float],
        frame_sec: float,
    ) -> list[tuple[int, int]]:
        max_frames = max(1, int(self._max_segment / frame_sec))
        if end_idx - start_idx <= max_frames:
            return [(start_idx, end_idx)]

        chunks: list[tuple[int, int]] = []
        cursor = start_idx
        while end_idx - cursor > max_frames:
            search_start = cursor + int(max_frames * 0.55)
            search_end = min(end_idx - 1, cursor + max_frames)
            if search_start >= search_end:
                cut = search_end
            else:
                # Corta no vale de menor energia RMS para evitar quebrar palavras no meio
                cut = min(range(search_start, search_end + 1), key=lambda idx: db_values[idx])
            chunks.append((cursor, cut))
            cursor = cut + 1
        if cursor < end_idx:
            chunks.append((cursor, end_idx))
        return chunks

    def segment(self, vocal_wav: Path | str) -> list[tuple[float, float]]:
        """Retorna lista ordenada de intervalos (start_s, end_s) com canto ativo."""
        db_values, duration = compute_frame_rms_db(vocal_wav, frame_ms=self._frame_ms)
        if not db_values or duration <= 0.0:
            return []

        ordered = sorted(db_values)
        floor_db = ordered[int(0.15 * (len(ordered) - 1))]
        peak_db = ordered[int(0.95 * (len(ordered) - 1))]
        if peak_db <= -90.0:
            return []

        threshold = max(floor_db + self._floor_margin_db, peak_db - self._dynamic_range_db)
        frame_sec = self._frame_ms / 1000.0

        active_runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for idx, val in enumerate(db_values):
            if val >= threshold:
                if run_start is None:
                    run_start = idx
            elif run_start is not None:
                active_runs.append((run_start, idx - 1))
                run_start = None
        if run_start is not None:
            active_runs.append((run_start, len(db_values) - 1))

        if not active_runs:
            return []

        # Converte para segundos com padding e funde lacunas curtas
        padded: list[tuple[float, float]] = []
        for s_idx, e_idx in active_runs:
            s_t = max(0.0, s_idx * frame_sec - self._padding)
            e_t = min(duration, (e_idx + 1) * frame_sec + self._padding)
            if padded and s_t - padded[-1][1] <= self._merge_gap:
                padded[-1] = (padded[-1][0], max(padded[-1][1], e_t))
            else:
                padded.append((s_t, e_t))

        final_ranges: list[tuple[float, float]] = []
        for s_t, e_t in padded:
            if e_t - s_t < self._min_segment:
                continue
            s_idx = int(s_t / frame_sec)
            e_idx = min(len(db_values) - 1, int(e_t / frame_sec))
            for cs, ce in self._split_long_segment(s_idx, e_idx, db_values, frame_sec):
                rs = round(max(0.0, cs * frame_sec), 3)
                re_ = round(min(duration, (ce + 1) * frame_sec), 3)
                if re_ - rs >= self._min_segment:
                    final_ranges.append((rs, re_))

        return final_ranges
