"""CLI principal do MusicIdentifier (`music-id`)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
from rich.console import Console
from rich.table import Table

from music_identifier.decision.calibration import (
    CalibrationSample,
    ThresholdCalibrator,
    save_thresholds_yaml,
)
from music_identifier.domain.models import IdentificationResult, TranscriptBundle
from music_identifier.domain.policies import AudioRegime, LanguageCode
from music_identifier.infra.config import load_config
from music_identifier.orchestration.factory import build_orchestrator
from music_identifier.orchestration.pipeline import PipelineProfile

app = typer.Typer(
    name="music-id",
    help="Identificador cego de músicas em áudios e vídeos ruidosos.",
    no_args_is_help=True,
)
console = Console()


def _render_result(result: IdentificationResult, *, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        return

    style = {
        "confirmed": "bold green",
        "candidates": "bold yellow",
        "unidentified": "bold red",
    }.get(result.status.value, "white")
    console.print(f"\n[bold]Status:[/bold] [{style}]{result.status.value.upper()}[/{style}]")
    console.print(f"[bold]Regime:[/bold] {result.regime.value}")
    console.print(f"[bold]Confiança:[/bold] {result.confidence:.2%}")
    if result.margin_ratio is not None:
        console.print(f"[bold]Margem:[/bold] {result.margin_ratio:.2f}x")
    console.print(f"[bold]Motivo:[/bold] {result.reason}")

    if result.candidates:
        table = Table(title="Top Candidatos")
        table.add_column("#", justify="right")
        table.add_column("Artista")
        table.add_column("Música")
        table.add_column("Score", justify="right")
        table.add_column("Regiões", justify="right")
        table.add_column("Fontes")
        for idx, cand in enumerate(result.candidates[:3], start=1):
            table.add_row(
                str(idx),
                cand.identity.artist,
                cand.identity.track,
                f"{cand.total_score:.3f}",
                str(cand.distinct_time_regions),
                ", ".join(cand.providers) or "-",
            )
        console.print(table)

    if result.top_match and result.top_match.evidences:
        ev_table = Table(title="Principais Evidências Alinhadas")
        ev_table.add_column("Tempo")
        ev_table.add_column("Fonte")
        ev_table.add_column("Ouvido")
        ev_table.add_column("Letra/Match")
        for ev in result.top_match.evidences[:5]:
            ts = (
                f"{ev.timestamp_start:.1f}s"
                if ev.timestamp_start is not None
                else "-"
            )
            ev_table.add_row(ts, ev.source.value, ev.heard_text[:48], ev.matched_lyric[:48])
        console.print(ev_table)

    if result.timings:
        total_s = sum(t.elapsed_seconds for t in result.timings)
        parts = ", ".join(f"{t.stage}={t.elapsed_seconds:.2f}s" for t in result.timings)
        console.print(f"[dim]Runtime total: {total_s:.2f}s ({parts})[/dim]")


@app.command()
def identify(
    media_path: Annotated[Path, typer.Argument(help="Caminho do vídeo ou áudio.")],
    profile: Annotated[PipelineProfile, typer.Option(help="Perfil de execução.")] = (
        PipelineProfile.BALANCED
    ),
    lang: Annotated[LanguageCode, typer.Option(help="Idioma sugerido (auto/pt/en).")] = (
        LanguageCode.AUTO
    ),
    work_dir: Annotated[Path, typer.Option(help="Diretório temporário de trabalho.")] = Path(
        "data/work"
    ),
    config_path: Annotated[Path, typer.Option("--config", help="Arquivo YAML principal.")] = Path(
        "configs/default.yaml"
    ),
    thresholds_path: Annotated[
        Path, typer.Option("--thresholds", help="Arquivo YAML de limiares.")
    ] = Path("configs/thresholds.yaml"),
    as_json: Annotated[bool, typer.Option("--json", help="Imprime saída em JSON.")] = False,
) -> None:
    """Identifica uma música a partir de um arquivo de vídeo/áudio (Blind Mode)."""
    cfg = load_config(config_path, thresholds_path)
    with build_orchestrator(cfg, mode="live") as ctx:
        result = ctx.orchestrator.identify_file(
            source_path=media_path,
            work_dir=work_dir,
            profile=profile,
            language_hint=lang,
        )
    _render_result(result, as_json=as_json)
    if not as_json and cfg.compute.worker == "colab":
        console.print(
            "\n[yellow]Lembrete:[/yellow] se terminou de usar o Colab, "
            "execute [bold]encerrar_colab.bat[/bold] para evitar gasto ocioso."
        )


@app.command("search-transcript")
def search_transcript(
    transcript_json: Annotated[Path, typer.Argument(help="JSON de TranscriptBundle.")],
    mode: Annotated[
        Literal["offline", "live"], typer.Option(help="Modo de busca (offline/live).")
    ] = "offline",
    regime: Annotated[AudioRegime, typer.Option(help="Regime acústico.")] = AudioRegime.LONG_LIVE,
    corpus_path: Annotated[
        Path, typer.Option("--corpus", help="Corpus offline JSON (quando --mode offline).")
    ] = Path("evaluation/fixtures/offline_corpus.json"),
    config_path: Annotated[Path, typer.Option("--config", help="Arquivo YAML principal.")] = Path(
        "configs/default.yaml"
    ),
    thresholds_path: Annotated[
        Path, typer.Option("--thresholds", help="Arquivo YAML de limiares.")
    ] = Path("configs/thresholds.yaml"),
    as_json: Annotated[bool, typer.Option("--json", help="Imprime saída em JSON.")] = False,
) -> None:
    """Executa busca e verificação profunda sobre um TranscriptBundle salvo (sem GPU)."""
    cfg = load_config(config_path, thresholds_path)
    bundle = TranscriptBundle.model_validate(
        json.loads(transcript_json.read_text(encoding="utf-8"))
    )
    with build_orchestrator(
        cfg,
        mode=mode,
        offline_corpus_path=corpus_path if mode == "offline" else None,
    ) as ctx:
        report = ctx.lyric_engine.identify_from_transcript(bundle)
        decision = ctx.decision_engine.decide(
            report,
            regime=regime,
            duration_seconds=bundle.duration_seconds,
        )
    _render_result(decision, as_json=as_json)


def _check_searxng(base_url: str) -> tuple[bool, str]:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/", timeout=2.5)
        if resp.status_code < 500:
            return True, f"acessível (HTTP {resp.status_code})"
        return False, f"respondeu HTTP {resp.status_code}"
    except Exception as exc:
        return False, f"offline ({type(exc).__name__})"


def _check_cmd(cmd: list[str]) -> tuple[bool, str]:
    if shutil.which(cmd[0]) is None:
        return False, "não encontrado no PATH"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode == 0:
            first_line = (proc.stdout or proc.stderr or "OK").strip().splitlines()[0]
            return True, first_line[:60]
        return False, f"exit {proc.returncode}"
    except Exception as exc:
        return False, f"erro ({type(exc).__name__})"


@app.command()
def doctor(
    config_path: Annotated[Path, typer.Option("--config", help="Arquivo YAML principal.")] = Path(
        "configs/default.yaml"
    ),
    thresholds_path: Annotated[
        Path, typer.Option("--thresholds", help="Arquivo YAML de limiares.")
    ] = Path("configs/thresholds.yaml"),
) -> None:
    """Verifica dependências locais, Colab, GPU, SearXNG e extras instalados."""
    cfg = load_config(config_path, thresholds_path)
    sx_url = (
        cfg.search.providers["searxng"].base_url
        if "searxng" in cfg.search.providers and cfg.search.providers["searxng"].base_url
        else "http://127.0.0.1:8888"
    )

    checks: list[tuple[str, bool, str, str]] = []
    ok, detail = _check_cmd(["ffmpeg", "-version"])
    checks.append(("FFmpeg", ok, detail, "obrigatório para ingestão/conversão"))
    ok, detail = _check_cmd(["ffprobe", "-version"])
    checks.append(("FFprobe", ok, detail, "opcional (diagnóstico de mídia)"))
    ok, detail = _check_cmd(["colab", "status", "-s", cfg.compute.colab_session])
    checks.append((f"Colab sessão ({cfg.compute.colab_session})", ok, detail, "Deep Path remoto"))
    ok, detail = _check_cmd(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    checks.append(("GPU local (nvidia-smi)", ok, detail, "opcional (worker: local)"))
    ok, detail = _check_searxng(sx_url)
    checks.append((f"SearXNG ({sx_url})", ok, detail, "busca live site:letras.mus.br"))

    shazam_ok = importlib.util.find_spec("shazamio") is not None
    checks.append(
        (
            "Pacote shazamio",
            shazam_ok,
            "instalado" if shazam_ok else "não instalado (extra 'fingerprint')",
            "Fast Path gratuito",
        )
    )
    fastapi_ok = importlib.util.find_spec("fastapi") is not None
    checks.append(
        (
            "Pacote fastapi",
            fastapi_ok,
            "instalado" if fastapi_ok else "não instalado (extra 'api')",
            "API HTTP opcional",
        )
    )
    checks.append(
        (
            "Limiares calibrados",
            cfg.thresholds.calibrated,
            "calibrado" if cfg.thresholds.calibrated else "provisório (<20 casos)",
            "Fase 5 calibração",
        )
    )

    table = Table(title="MusicIdentifier — Doctor")
    table.add_column("Componente")
    table.add_column("Status")
    table.add_column("Detalhe")
    table.add_column("Uso")
    for name, status_ok, info, usage in checks:
        badge = "[green]OK[/green]" if status_ok else "[yellow]PENDENTE[/yellow]"
        table.add_row(name, badge, info, usage)
    console.print(table)


@app.command()
def calibrate(
    manifest_path: Annotated[
        Path, typer.Option("--manifest", help="Manifest do Golden Dataset.")
    ] = Path("evaluation/manifest.yaml"),
    corpus_path: Annotated[
        Path, typer.Option("--corpus", help="Corpus offline JSON.")
    ] = Path("evaluation/fixtures/offline_corpus.json"),
    thresholds_path: Annotated[
        Path, typer.Option("--thresholds", help="Arquivo YAML de limiares.")
    ] = Path("configs/thresholds.yaml"),
    write: Annotated[
        bool, typer.Option("--write", help="Grava o resultado em --thresholds.")
    ] = False,
) -> None:
    """Executa calibração Risco-Cobertura sobre o Golden Dataset offline."""
    import yaml

    cfg = load_config(thresholds_path=thresholds_path)
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    samples: list[CalibrationSample] = []

    with build_orchestrator(cfg, mode="offline", offline_corpus_path=corpus_path) as ctx:
        for case in raw["cases"]:
            fixture_path = manifest_path.parent / case["fixture"]
            bundle = TranscriptBundle.model_validate(
                json.loads(fixture_path.read_text(encoding="utf-8"))
            )
            report = ctx.lyric_engine.identify_from_transcript(bundle)
            expected_key = None
            if case.get("expected_artist") and case.get("expected_track"):
                from music_identifier.domain.models import canonicalize_text

                expected_key = (
                    f"{canonicalize_text(case['expected_artist'])}"
                    f"::{canonicalize_text(case['expected_track'])}"
                )
            samples.append(
                CalibrationSample(
                    case_id=case["id"],
                    regime=AudioRegime(case["regime"]),
                    expected_key=expected_key,
                    candidates=report.candidates,
                    duration_seconds=bundle.duration_seconds,
                )
            )

    report_cal = ThresholdCalibrator().calibrate(samples, base_thresholds=cfg.thresholds)
    table = Table(title=f"Curva Risco-Cobertura ({report_cal.samples_evaluated} amostras)")
    table.add_column("Limiar", justify="right")
    table.add_column("Confirmados", justify="right")
    table.add_column("Precision@Conf", justify="right")
    table.add_column("Cobertura", justify="right")
    table.add_column("FP", justify="right")
    for pt in report_cal.curve[::2]:
        table.add_row(
            f"{pt.threshold:.2f}",
            str(pt.confirmed_count),
            f"{pt.precision_at_confirmed:.1%}",
            f"{pt.coverage:.1%}",
            str(pt.false_positives),
        )
    console.print(table)
    console.print(
        f"[bold]Recomendado:[/bold] long_confirmed={report_cal.recommended.long_confirmed_score} "
        f"(precision={report_cal.selected_precision:.1%}, "
        f"cobertura={report_cal.selected_coverage:.1%}, "
        f"fp={report_cal.false_positives}, "
        f"calibrated={report_cal.recommended.calibrated})"
    )
    if write:
        save_thresholds_yaml(report_cal.recommended, thresholds_path)
        console.print(f"[green]Salvo em {thresholds_path}[/green]")


if __name__ == "__main__":
    app()
