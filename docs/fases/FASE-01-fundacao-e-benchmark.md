# Fase 1 — Fundação Arquitetural, Contratos e Harness de Benchmark

## Objetivo

Estabelecer a fundação limpa do repositório (Arquitetura Hexagonal), formalizar os contratos de domínio, arquivar os protótipos experimentais sem perder histórico e criar um harness de avaliação cega sobre os dados já coletados — servindo de **linha de base mensurável** para todas as fases seguintes.

## Pré-requisitos

- Documentação e ADRs aprovados em `docs/` (concluído).
- Python 3.12+ e `uv` disponíveis localmente.

## Entregas Técnicas

1. **Empacotamento e qualidade de código:**
   - Criar `pyproject.toml` (gestão via `uv`, extras opcionais por domínio: `search`, `audio`, `asr`, `fingerprint`, `dev`).
   - Configurar `ruff` (lint/format), checagem de tipos (`mypy` ou `pyright`) e `pytest`.
2. **Camada de Domínio (`src/music_identifier/domain/`):**
   - `models.py`: DTOs imutáveis (`Pydantic v2`) — `AudioInput`, `AudioTriage`, `Stem`, `WordToken`, `TranscriptSegment`, `TranscriptBundle`, `SearchQuery`, `Candidate`, `AlignedEvidence`, `VerificationReport`, `IdentificationResult`.
   - `ports.py`: `Protocol`s desacoplados — `AudioSeparator`, `Transcriber`, `ComputeWorker`, `Fingerprinter`, `SearchProvider`, `LyricsFetcher`, `LanguageProfile`.
   - `policies.py`: enums (`IdentificationStatus`: `CONFIRMED`, `CANDIDATES`, `UNIDENTIFIED`; `AudioRegime`) e contratos de decisão.
3. **Infraestrutura Transversal (`src/music_identifier/infra/`):**
   - `cache.py`: interface e implementação SQLite persistente (consultas SERP + letras).
   - `rate_limit.py`: token bucket com jitter + Circuit Breaker por provider.
   - `telemetry.py`: logging estruturado e medição de tempo por estágio.
4. **Configurações iniciais (`configs/`):**
   - `default.yaml`: perfis (`fast`, `balanced`, `deep_live`), providers ativos e caminhos.
   - `thresholds.yaml`: estrutura inicial de limiares (será calibrada na Fase 5).
5. **Arquivamento controlado (`legacy/`):**
   - Mover os scripts experimentais de `identificar-musica/` para `legacy/` preservando transcrições, logs e JSONs históricos como referência.
6. **Harness de Benchmark (`evaluation/`):**
   - `manifest.yaml`: casos iniciais rotulados usando os dados já existentes (`show1`, `show2`, `show3`, `show4`, Magnólia Caru — sem uso de título/metadados).
   - `fixtures/`: transcrições salvas em JSON normalizado para testes rápidos e sem GPU.
   - `run_benchmark.py`: reporta Top-1 Accuracy, Top-3 Recall, False Positive Rate, taxa de abstenção e latência por estágio.

## Critérios de Pronto (DoD)

- [x] `pyproject.toml` instalado em ambiente virtual limpo (`uv sync --extra dev`).
- [x] `domain/` sem nenhuma importação de I/O, rede, PyTorch, FFmpeg ou libs de ASR.
- [x] `pytest` passando com testes unitários de validação dos DTOs, `cache.py` e `rate_limit.py`.
- [x] `evaluation/run_benchmark.py` executando localmente em segundos e gerando relatório de baseline reproduzível.
- [x] Scripts antigos preservados em `legacy/` sem perda de dados.
