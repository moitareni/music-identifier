# Documentação — MusicIdentifier

Índice central do planejamento arquitetural, decisões de engenharia e fases de execução do **MusicIdentifier** — identificador cego de músicas em vídeos e áudios com ruído ambiente, shows ao vivo, conversas sobrepostas e gravações degradadas.

> **Regra de Ouro (Blind Identification):** o sistema identifica músicas exclusivamente pelo áudio. Título, descrição e metadados de vídeo/arquivo nunca são usados como pista.

## Mapa da Documentação

| Documento | Conteúdo |
|---|---|
| [ARQUITETURA.md](ARQUITETURA.md) | Arquitetura Hexagonal (Ports & Adapters), pipeline híbrida completa (Fast Path + Deep Path), motor independente de busca e verificação, matriz de limiares e estrutura de diretórios |
| [DECISOES-ARQUITETURAIS.md](DECISOES-ARQUITETURAIS.md) | Registro formal das 5 decisões arquiteturais (ADRs 001–005) aprovadas para o projeto |

### Fases de Execução

| Fase | Documento | Foco Principal |
|---|---|---|
| **Fase 1** | [FASE-01-fundacao-e-benchmark.md](fases/FASE-01-fundacao-e-benchmark.md) | Estrutura de pacote, contratos `domain/`, `infra/`, arquivamento em `legacy/` e harness de benchmark |
| **Fase 2** | [FASE-02-motor-busca-e-verificacao.md](fases/FASE-02-motor-busca-e-verificacao.md) | Motor independente `lyric_search_engine` (busca open-source + fonética PT-BR/EN + Smith-Waterman) e `DecisionEngine` de 3 estados |
| **Fase 3** | [FASE-03-pipeline-audio-e-dual-asr.md](fases/FASE-03-pipeline-audio-e-dual-asr.md) | Pipeline de áudio (Mel-Band RoFormer puro + Singing-Aware RMS), Dual-ASR isolado (Whisper + Qwen3-ASR) e `ColabWorker` |
| **Fase 4** | [FASE-04-fast-path-acustico.md](fases/FASE-04-fast-path-acustico.md) | Triagem acústica, separação fala/música (`BandIt`/CASS) e fingerprinting plugável (`shazamio` / `ACRCloud`) |
| **Fase 5** | [FASE-05-calibracao-e-producao.md](fases/FASE-05-calibracao-e-producao.md) | Golden Dataset ampliado (20–30 casos), calibração Risco-Cobertura, desempate acústico opcional, GPU local e CLI/API final |

## Referência Histórica

- [`legacy/README.md`](../legacy/README.md): scripts originais dos protótipos experimentais (2026-12-15 e 2026-12-21) preservados apenas para consulta histórica.
- [`evaluation/manifest.yaml`](../evaluation/manifest.yaml): Golden Dataset inicial extraído das transcrições reais anteriores.

## Controle Rápido do Runtime GPU (Google Colab)

Enquanto o processamento pesado rodar no Google Colab (ver [ADR-003](DECISOES-ARQUITETURAIS.md#adr-003-execucao-gpu-abstraida-colab-inicialmente-local-futuramente)), utilize os scripts na raiz do projeto:

- **Iniciar / preparar runtime GPU:**
  ```bat
  iniciar_colab.bat
  ```
  Ou com GPU e nome de sessão customizados:
  ```bat
  iniciar_colab.bat L4 music-identifier
  iniciar_colab.bat T4 meu-teste
  ```
  O script verifica o `colab` CLI, reutiliza a sessão caso já esteja ativa (ou cria uma nova, com fallback automático `L4 → T4` se o padrão `L4` falhar), instala [requirements-colab.txt](../requirements-colab.txt) e executa [scripts/colab_healthcheck.py](../scripts/colab_healthcheck.py).

- **Encerrar runtime GPU (evita consumo ocioso de compute units):**
  ```bat
  encerrar_colab.bat
  ```
  Ou encerrar sessão específica / todas:
  ```bat
  encerrar_colab.bat meu-teste
  encerrar_colab.bat --all
  ```

- **Ajuda sem alocar VM:**
  ```bat
  iniciar_colab.bat --help
  encerrar_colab.bat --help
  ```

## Comandos da CLI (`music-id`)

```powershell
# Diagnóstico do ambiente (FFmpeg, Colab, GPU local, SearXNG, extras)
uv run music-id doctor

# Busca e verificação sobre transcrição salva (sem GPU)
uv run music-id search-transcript evaluation/fixtures/show2_bullet_bane_sentir.json --mode offline

# Identificação completa de áudio/vídeo (Blind Mode)
uv run music-id identify caminho/do/video.mp4 --profile balanced

# Calibração Risco-Cobertura sobre o Golden Dataset
uv run music-id calibrate
```
