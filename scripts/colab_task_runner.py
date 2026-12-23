"""Runner remoto do MusicIdentifier para Google Colab.

Executa cada tarefa pesada em um SUBPROCESSO Python totalmente isolado para evitar
segfault/conflito CUDA entre CTranslate2 (faster-whisper), PyTorch (qwen-asr) e
audio-separator, liberando 100% da VRAM ao fim de cada etapa.

Variáveis de ambiente esperadas:
  TASK_NAME   : separate_vocals | separate_cass | transcribe_whisper | transcribe_qwen
  TASK_INPUT  : caminho do JSON de entrada
  TASK_OUTPUT : caminho do JSON de saída
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_SEPARATE_WORKER = r"""
import json, math, os, shutil, struct, subprocess, sys, wave
from pathlib import Path
from audio_separator.separator import Separator

in_path, out_path = sys.argv[1], sys.argv[2]
payload = json.loads(Path(in_path).read_text(encoding="utf-8"))

audio_path = payload["audio_path"]
output_dir = Path(payload.get("output_dir", "/content/music_identifier/stems"))
output_dir.mkdir(parents=True, exist_ok=True)
model_name = payload.get("model_name", "vocals_mel_band_roformer.ckpt")
ensemble_model = payload.get("ensemble_model")

def _to_16k(src: str, dst: str) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-ar", "16000", "-ac", "1"]
    subprocess.run([*cmd, "-c:a", "pcm_s16le", dst], check=True)

def _mean_db(wav_path: str) -> float | None:
    with wave.open(wav_path, "rb") as wf:
        if wf.getsampwidth() != 2:
            return None
        frames = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(frames)//2}h", frames)
    if not samples:
        return None
    sq = sum((s / 32768.0) ** 2 for s in samples) / len(samples)
    if sq <= 1e-12:
        return -120.0
    return round(10.0 * math.log10(sq), 2)

def _run_sep(ckpt: str, sub_dir: Path) -> str:
    sub_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(output_dir=str(sub_dir), output_format="WAV")
    sep.load_model(model_filename=ckpt)
    files = sep.separate(audio_path)
    vocals = [f for f in files if "(vocals)" in f.lower()]
    if not vocals:
        vocals = [
            f
            for f in files
            if "vocal" in f.lower()
            and "(other)" not in f.lower()
            and "instrumental" not in f.lower()
        ]
    chosen = vocals[0] if vocals else files[0]
    p = Path(chosen)
    return str(p if p.is_absolute() else sub_dir / p)

stem_44k = _run_sep(model_name, output_dir / "primary")
active_model = model_name

if ensemble_model:
    alt_stem = _run_sep(ensemble_model, output_dir / "alt")
    blended = str(output_dir / "vocals_ensemble.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", stem_44k, "-i", alt_stem,
            "-filter_complex", "amix=inputs=2:duration=longest:weights=0.5 0.5",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", blended,
        ],
        check=True,
    )
    stem_44k = blended
    active_model = f"{model_name}+{ensemble_model}"

stem_16k = str(output_dir / f"{Path(stem_44k).stem}_16k.wav")
_to_16k(stem_44k, stem_16k)

result = {
    "stems": [
        {
            "kind": "vocals",
            "path": stem_16k,
            "sample_rate": 16000,
            "model_name": active_model,
            "mean_db": _mean_db(stem_16k),
        }
    ],
    "raw_stem_44k": stem_44k,
}
Path(out_path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
"""

_WHISPER_WORKER = r"""
import ctypes, glob, json, sys
from pathlib import Path

for so in glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib/lib*.so*"):
    try:
        ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import soundfile as sf
from faster_whisper import WhisperModel

in_path, out_path = sys.argv[1], sys.argv[2]
payload = json.loads(Path(in_path).read_text(encoding="utf-8"))

model_size = payload.get("model_size", "large-v3")
beam_size = int(payload.get("beam_size", 5))
language = payload.get("language")
if language == "auto":
    language = None

audio, _sr = sf.read(payload["audio_path"], dtype="float32")
model = WhisperModel(model_size, device="cuda", compute_type="float16")
segments, info = model.transcribe(
    audio,
    language=language,
    beam_size=beam_size,
    condition_on_previous_text=False,
    word_timestamps=True,
)

out_segments = []
for seg in segments:
    words = []
    for w in (seg.words or []):
        words.append({
            "text": w.word.strip(),
            "start": round(float(w.start), 3),
            "end": round(float(w.end), 3),
            "prob": round(float(w.probability), 4) if w.probability is not None else None,
        })
    out_segments.append({
        "start": round(float(seg.start), 3),
        "end": round(float(seg.end), 3),
        "text": seg.text.strip(),
        "asr_engine": f"whisper-{model_size}",
        "avg_logprob": round(float(seg.avg_logprob), 4) if seg.avg_logprob is not None else None,
        "no_speech_prob": (
            round(float(seg.no_speech_prob), 4) if seg.no_speech_prob is not None else None
        ),
        "compression_ratio": (
            round(float(seg.compression_ratio), 4) if seg.compression_ratio is not None else None
        ),
        "words": words,
    })

result = {
    "engine": f"whisper-{model_size}",
    "detected_language": getattr(info, "language", None),
    "segments": out_segments,
}
Path(out_path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
"""

_QWEN_WORKER = r"""
import json, subprocess, sys, tempfile
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel

in_path, out_path = sys.argv[1], sys.argv[2]
payload = json.loads(Path(in_path).read_text(encoding="utf-8"))

audio_path = payload["audio_path"]
model_id = payload.get("model_id", "Qwen/Qwen3-ASR-1.7B")
lang_map = {"pt": "Portuguese", "en": "English"}
language = lang_map.get(payload.get("language", "auto"))
ranges = payload.get("segments")

model = Qwen3ASRModel.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0")
out_segments = []

if ranges:
    with tempfile.TemporaryDirectory(prefix="qwen_clips_") as tmp_dir:
        for idx, (start, end) in enumerate(ranges):
            clip = str(Path(tmp_dir) / f"clip_{idx}.wav")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", audio_path,
                    "-ss", f"{float(start):.3f}",
                    "-to", f"{float(end):.3f}",
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", clip,
                ],
                check=True,
            )
            res = model.transcribe(audio=clip, language=language)
            text = (res[0].text or "").strip() if res else ""
            if text:
                out_segments.append({
                    "start": round(float(start), 3),
                    "end": round(float(end), 3),
                    "text": text,
                    "asr_engine": "qwen3-asr-1.7b",
                    "words": [],
                })
else:
    res = model.transcribe(audio=audio_path, language=language)
    text = (res[0].text or "").strip() if res else ""
    if text:
        out_segments.append({
            "start": 0.0,
            "end": float(payload.get("duration_seconds", 0.0)),
            "text": text,
            "asr_engine": "qwen3-asr-1.7b",
            "words": [],
        })

result = {
    "engine": "qwen3-asr-1.7b",
    "segments": out_segments,
}
Path(out_path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
"""

_CASS_WORKER = r"""
import json, sys
from pathlib import Path
from audio_separator.separator import Separator

in_path, out_path = sys.argv[1], sys.argv[2]
payload = json.loads(Path(in_path).read_text(encoding="utf-8"))

audio_path = payload["audio_path"]
output_dir = Path(payload.get("output_dir", "/content/music_identifier/stems")) / "cass"
output_dir.mkdir(parents=True, exist_ok=True)
model_name = payload.get("model_name", "bandit_plus_dnr.ckpt")

sep = Separator(output_dir=str(output_dir), output_format="WAV")
sep.load_model(model_filename=model_name)
files = sep.separate(audio_path)

stems = []
for f in files:
    p = Path(f)
    full = str(p if p.is_absolute() else output_dir / p)
    lower = p.name.lower()
    if "music" in lower or "instrumental" in lower:
        kind = "music"
    elif "speech" in lower or "dialogue" in lower or "vocal" in lower:
        kind = "speech"
    else:
        kind = "other"
    stems.append({
        "kind": kind,
        "path": full,
        "sample_rate": 44100,
        "model_name": model_name,
    })

stems.sort(key=lambda s: 0 if s["kind"] == "music" else 1)
Path(out_path).write_text(json.dumps({"stems": stems}, ensure_ascii=False), encoding="utf-8")
"""

TASK_WORKERS = {
    "separate_vocals": _SEPARATE_WORKER,
    "separate_cass": _CASS_WORKER,
    "transcribe_whisper": _WHISPER_WORKER,
    "transcribe_qwen": _QWEN_WORKER,
}


def main() -> int:
    task_name = os.environ.get("TASK_NAME", "")
    input_path = os.environ.get("TASK_INPUT", "")
    output_path = os.environ.get("TASK_OUTPUT", "")

    if task_name not in TASK_WORKERS:
        print(f"[ERRO] TASK_NAME inválido: '{task_name}'", file=sys.stderr)
        return 1
    if not input_path or not output_path:
        print("[ERRO] TASK_INPUT e TASK_OUTPUT são obrigatórios.", file=sys.stderr)
        return 1

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"[colab_task_runner] running {task_name}...", flush=True)
    proc = subprocess.run(
        [sys.executable, "-c", TASK_WORKERS[task_name], input_path, output_path],
        check=False,
    )
    print(f"[colab_task_runner] finished {task_name} (exit={proc.returncode})", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
