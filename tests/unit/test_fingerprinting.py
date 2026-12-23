"""Testes unitários do Fast Path: janelas RMS, BandIt CASS, Shazam, ACRCloud e FastPathRunner."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

import httpx

from music_identifier.audio_pipeline.separators.bandit_cass import (
    BandItCASSSeparator,
    select_fingerprint_windows,
    slice_wav_window,
)
from music_identifier.domain.models import AudioInput, AudioTriage
from music_identifier.domain.policies import AudioRegime
from music_identifier.fingerprinting import (
    ACRCloudFingerprinter,
    FastPathRunner,
    ShazamFingerprinter,
    build_acrcloud_signature,
)
from music_identifier.infra.cache import SQLiteCache


def _write_wav(path: Path, blocks: list[tuple[float, float]], sample_rate: int = 8000) -> None:
    samples: list[int] = []
    phase = 0.0
    for duration, amp in blocks:
        for _ in range(int(sample_rate * duration)):
            samples.append(int(max(-1.0, min(1.0, amp * math.sin(phase))) * 32767))
            phase += 2.0 * math.pi * 440.0 / sample_rate
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_select_windows_and_slice_wav(tmp_path: Path) -> None:
    src = tmp_path / "bar.wav"
    _write_wav(
        src,
        [
            (5.0, 0.005),
            (12.0, 0.6),
            (6.0, 0.005),
            (12.0, 0.6),
        ],
    )
    windows = select_fingerprint_windows(src, window_seconds=10.0, max_windows=2)
    assert len(windows) == 2
    clipped = slice_wav_window(src, tmp_path / "clip.wav", windows[0][0], windows[0][1])
    assert clipped.exists()
    with wave.open(str(clipped), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    assert 9.5 <= dur <= 10.5


def test_shazam_multi_window_early_stop_and_cache(tmp_path: Path) -> None:
    src = tmp_path / "song.wav"
    # Amplitudes distintas garantem hashes SHA-256 diferentes entre janelas
    _write_wav(src, [(10.0, 0.45), (10.0, 0.55), (10.0, 0.65)])
    calls = [0]

    def fake_recognize(_: str) -> dict[str, Any]:
        calls[0] += 1
        return {
            "track": {
                "title": "Sentir",
                "subtitle": "Bullet Bane",
                "url": "https://www.shazam.com/track/123/sentir",
            },
            "matches": [{"offset": 12.3}],
        }

    with SQLiteCache(":memory:") as cache:
        fp = ShazamFingerprinter(
            recognize_fn=fake_recognize,
            cache=cache,
            window_seconds=10.0,
            max_windows=3,
        )
        cands = fp.identify(str(src))
        assert len(cands) == 1
        assert cands[0].identity.canonical_key == "bullet bane::sentir"
        assert cands[0].total_score >= 0.85
        assert cands[0].distinct_time_regions == 2
        assert calls[0] == 2  # early stop após 2 janelas concordantes

        # Segunda chamada usa cache (0 novas chamadas)
        _ = fp.identify(str(src))
        assert calls[0] == 2


def test_acrcloud_signature_music_humming_and_no_result(tmp_path: Path) -> None:
    sig = build_acrcloud_signature("key", "secret", 1700000000)
    assert sig and isinstance(sig, str)

    audio = tmp_path / "clip.wav"
    _write_wav(audio, [(5.0, 0.4)])
    mode = ["music"]

    def handler(request: httpx.Request) -> httpx.Response:
        if mode[0] == "empty":
            return httpx.Response(200, json={"status": {"code": 1001, "msg": "No result"}})
        if mode[0] == "humming":
            return httpx.Response(
                200,
                json={
                    "status": {"code": 0, "msg": "Success"},
                    "metadata": {
                        "humming": [
                            {
                                "title": "Sentir",
                                "artists": [{"name": "Bullet Bane"}],
                                "score": 80,
                            }
                        ]
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "status": {"code": 0, "msg": "Success"},
                "metadata": {
                    "music": [
                        {
                            "title": "Sentir",
                            "artists": [{"name": "Bullet Bane"}],
                            "score": 92,
                        }
                    ]
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        fp = ACRCloudFingerprinter(
            host="identify-us-west-2.acrcloud.com",
            access_key="key",
            access_secret="secret",
            client=client,
            clock=lambda: 1700000000.0,
        )
        c_music = fp.identify(str(audio))
        assert len(c_music) == 1
        assert c_music[0].total_score == 0.92

        mode[0] = "humming"
        audio2 = tmp_path / "clip2.wav"
        _write_wav(audio2, [(6.0, 0.4)])
        c_hum = fp.identify(str(audio2))
        assert len(c_hum) == 1
        assert c_hum[0].total_score == 0.68  # 0.80 * 0.85

        mode[0] = "empty"
        audio3 = tmp_path / "clip3.wav"
        _write_wav(audio3, [(7.0, 0.4)])
        assert fp.identify(str(audio3)) == []


def test_fast_path_triggers_bandit_cass_when_raw_fails(tmp_path: Path) -> None:
    raw = tmp_path / "vlog.wav"
    music_stem = tmp_path / "music_only.wav"
    _write_wav(raw, [(8.0, 0.4)])
    _write_wav(music_stem, [(8.0, 0.4)])

    class _FakeCASSWorker:
        worker_name = "fake"

        def is_available(self) -> bool:
            return True

        def run_task(self, task_name: str, payload: dict[str, object]) -> dict[str, object]:
            assert task_name == "separate_cass"
            return {
                "stems": [
                    {
                        "kind": "music",
                        "path": str(music_stem),
                        "sample_rate": 8000,
                        "model_name": "bandit_plus_dnr.ckpt",
                    }
                ]
            }

    def recognize(path: str) -> dict[str, Any]:
        if Path(path).name == "music_only.wav":
            return {
                "track": {"title": "Sentir", "subtitle": "Bullet Bane"},
                "matches": [{"offset": 1.0}],
            }
        return {}

    runner = FastPathRunner(
        fingerprinters=[ShazamFingerprinter(recognize_fn=recognize, max_windows=1)],
        cass_separator=BandItCASSSeparator(_FakeCASSWorker()),
    )
    outcome = runner.run(
        audio=AudioInput(opaque_id="vlog1", audio_path=str(raw), duration_seconds=8.0),
        triage=AudioTriage(
            duration_seconds=8.0,
            recommended_regime=AudioRegime.SHORT_CLIP,
            should_run_cass=True,
        ),
        output_dir=str(tmp_path / "cass"),
    )
    assert outcome.used_cass is True
    assert len(outcome.candidates) == 1
    assert outcome.candidates[0].identity.canonical_key == "bullet bane::sentir"
