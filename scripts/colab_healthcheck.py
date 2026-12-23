"""Healthcheck seguro para o runtime GPU do MusicIdentifier no Google Colab.

Executa via:
  colab exec -s <sessao> -f scripts/colab_healthcheck.py

Importante:
- Usa importlib.util.find_spec para verificar faster_whisper, audio_separator,
  qwen_asr e soundfile sem carregar CTranslate2 e PyTorch CUDA ao mesmo tempo
  (carrega-los juntos no mesmo processo pode causar segfault).
- Importa torch isoladamente apenas para reportar disponibilidade da GPU e VRAM.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from pathlib import Path

BASE_DIR = Path("/content/music_identifier")
SUBDIRS = ("work", "stems", "outputs")
REQUIRED_MODULES = (
    "torch",
    "soundfile",
    "audio_separator",
    "faster_whisper",
    "qwen_asr",
)


def ensure_dirs() -> None:
    for sub in SUBDIRS:
        (BASE_DIR / sub).mkdir(parents=True, exist_ok=True)


def check_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def check_modules() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for name in REQUIRED_MODULES:
        try:
            results[name] = importlib.util.find_spec(name) is not None
        except Exception:
            results[name] = False
    return results


def check_cuda() -> tuple[bool, str]:
    try:
        import torch
    except Exception as exc:
        return False, f"falha ao importar torch: {exc}"

    if not torch.cuda.is_available():
        return False, "CUDA indisponivel neste runtime"

    idx = 0
    name = torch.cuda.get_device_name(idx)
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    free_gb = free_bytes / (1024**3)
    total_gb = total_bytes / (1024**3)
    return True, f"{name} ({free_gb:.1f} GB livres / {total_gb:.1f} GB totais)"


def main() -> int:
    ensure_dirs()
    ffmpeg_path = check_ffmpeg()
    modules = check_modules()
    cuda_ok, cuda_info = check_cuda()

    print("=== MusicIdentifier — Healthcheck Colab ===")
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")
    print(f"Diretorio: {BASE_DIR} (subpastas: {', '.join(SUBDIRS)})")
    print(f"FFmpeg:   {ffmpeg_path or 'AUSENTE'}")
    print(f"GPU/CUDA: {cuda_info}")
    print("Pacotes:")
    missing: list[str] = []
    for mod, ok in modules.items():
        status = "OK" if ok else "AUSENTE"
        print(f"  - {mod}: {status}")
        if not ok:
            missing.append(mod)

    has_error = False
    if not ffmpeg_path:
        print("[ERRO] FFmpeg nao encontrado no PATH do Colab.", file=sys.stderr)
        has_error = True
    if not cuda_ok:
        print("[ERRO] GPU CUDA nao disponivel.", file=sys.stderr)
        has_error = True
    if missing:
        print(
            f"[ERRO] Dependencias ausentes: {', '.join(missing)}",
            file=sys.stderr,
        )
        has_error = True

    if has_error:
        return 1

    print(
        "[OK] Runtime pronto para uso. "
        "Lembre-se de rodar encerrar_colab.bat ao finalizar."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
