# Arquitetura do Sistema — MusicIdentifier

Este documento descreve a arquitetura alvo do **MusicIdentifier**, combinando **Arquitetura Hexagonal (Ports & Adapters)** com uma **pipeline híbrida em múltiplos estágios** orientada a evidências e calibração de confiança.

---

## 1. Princípios Arquiteturais

1. **Identificação estritamente cega (Blind Mode):** nenhum metadado de título, descrição, canal ou nome de arquivo entra no pipeline de decisão.
2. **Arquitetura híbrida (Fast Path → Deep Path):** músicas gravadas tocando no ambiente são resolvidas rapidamente por fingerprinting acústico (com separação fala/música quando necessário); shows ao vivo, covers e áudios severamente degradados seguem para transcrição vocal (ALT) e verificação profunda de letras.
3. **Preservação do conhecimento empírico validado:**
   - **Mel-Band RoFormer puro** supera pós-processamento agressivo (de-crowd, de-reverb genérico, VoiceFixer, spectral gating e EQ/compressão pesada degradaram o canto nos testes).
   - **VAD genérico apaga canto real** (`no_speech_prob` entre `0.68` e `0.82` em trechos reais cantados).
   - **Dorking (`"trecho" site:letras.mus.br`) funciona** quando as consultas são selecionadas e espaçadas corretamente.
   - **Isolamento obrigatório de processos ASR:** `faster-whisper` (CTranslate2/cuDNN) e `qwen-asr` (`torch`) nunca compartilham o mesmo processo Python.
4. **Open-source primeiro, extensível por adapters:** componentes pagos ou proprietários (Serper, Brave, ACRCloud, LLMs multimodais) entram apenas atrás de interfaces plugáveis opcionais.
5. **Predição seletiva e explicável:** o sistema nunca força chute binário — opera em 3 estados (`CONFIRMED`, `CANDIDATES`, `UNIDENTIFIED`) com evidências auditáveis.

---

## 2. Fluxo End-to-End (Pipeline Híbrida)

```mermaid
flowchart TD
    A["Input: Vídeo ou Áudio (Blind Mode: metadados removidos)"] --> B["Stage 0: Ingestão e Triagem Acústica"]
    B -->|"Detecta fala + música de fundo"| C1["CASS: Separação Fala vs Música (BandIt)"]
    B -->|"Áudio original"| C2["Stage 1: Fast Path — Fingerprinting Acústico"]
    C1 -->|"Stem de Música"| C2
    C2 -->|"Match Forte (offsets consistentes)"| G["Stage 4: DecisionEngine (3 estados)"]
    C2 -->|"Sem Match / Show ao Vivo / Baixo SNR"| D["Stage 2: Deep Path — Limpeza e Transcrição (ALT)"]

    subgraph DEEP ["Stage 2: Pipeline Otimizada de Áudio e Dual-ASR"]
        D --> D1["Separação Vocal: Mel-Band RoFormer (stem puro)"]
        D1 --> D2["Singing-Aware Segmentation (energia RMS no stem)"]
        D2 --> D3["Worker Isolado A: Whisper large-v3 (word_timestamps=True)"]
        D2 --> D4["Worker Isolado B: Qwen3-ASR-1.7B"]
        D3 --> D5["TranscriptFuser (consenso lexical/fonético + anti-alucinação)"]
        D4 --> D5
        D5 -.->|"Fallback condicional: baixa concordância"| D6["Retry: BS-RoFormer / Ensemble Mel+BS"]
        D6 -.-> D5
    end

    D5 --> E["Stage 3: lyric_search_engine (Sub-pacote Isolado)"]

    subgraph SEARCH ["Motor Independente de Busca e Verificação"]
        E --> E1["QueryPlanner Multi-Lane (3 pistas em ondas + early stopping)"]
        E1 --> E2["SearchFederation (Cache + Rate Limiter + Circuit Breaker)"]
        E2 -->|"SearXNG Dorking + Índice Local FTS5 + Vagalume/Genius"| E3["Fusão de Candidatos (RRF — foco em Recall)"]
        E3 --> E4["LyricsFetcher & Normalizer (Top-K candidatos)"]
        E4 --> E5["DeepLyricVerifier (Lexical + Fonético Smith-Waterman + Ordem Temporal)"]
    end

    E5 --> G
    G --> H1["CONFIRMED: 1 música + evidências + score calibrado"]
    G --> H2["CANDIDATES: Top-3 prováveis + motivo da ambiguidade"]
    G --> H3["UNIDENTIFIED: abstenção honesta + diagnóstico"]
```

---

## 3. Camadas da Arquitetura Hexagonal (Ports & Adapters)

```mermaid
flowchart LR
    subgraph Interfaces ["Interfaces (Entrada)"]
        CLI["CLI (Typer)"]
        API["API HTTP (FastAPI - opcional)"]
        EVAL["Benchmark Runner"]
    end

    subgraph Application ["Orquestração (Use Cases)"]
        ORCH["IdentificationOrchestrator"]
    end

    subgraph Domain ["Domínio Puro (Zero I/O, Zero ML Frameworks)"]
        MODELS["Entidades e DTOs (Pydantic v2)"]
        PORTS["Ports (Python Protocols)"]
        POLICIES["Regras de Decisão e Enums"]
    end

    subgraph Adapters ["Adapters e Motores Especializados"]
        AUDIO["audio_pipeline (FFmpeg, BandIt, RoFormer)"]
        ASR["transcription (WhisperWorker, QwenWorker)"]
        FP["fingerprinting (ShazamIO, ACRCloud)"]
        SEARCH["lyric_search_engine (Planner, Federation, Fetcher, Verifier)"]
        INFRA["infra (SQLite Cache, RateLimiter, CircuitBreaker, ComputeWorker)"]
    end

    CLI --> ORCH
    API --> ORCH
    EVAL --> ORCH
    ORCH --> DOMAIN
    AUDIO -.implementa.-> PORTS
    ASR -.implementa.-> PORTS
    FP -.implementa.-> PORTS
    SEARCH -.implementa.-> PORTS
    SEARCH --> INFRA
```

### Detalhamento dos Estágios

#### Stage 0 — Ingestão Blind Mode e Triagem Acústica
- Remove metadados e nomes originais antes de expor o áudio ao pipeline (`ingest.py`).
- Calcula métricas objetivas: duração total, piso de ruído, energia RMS, SNR estimado e indicativo de fala sobreposta (`triage.py`).

#### Stage 1 — Fast Path Acústico
- Quando detecta diálogo/fala sobre música de fundo (vlogs, bares, rua, TV), aciona **BandIt (CASS)** para isolar o stem de música.
- Executa **fingerprinting plugável** (`shazamio` por padrão; `ACRCloud` opcional) no áudio bruto e/ou stem de música.
- Em caso de match forte com offsets temporais consistentes, encerra imediatamente no `DecisionEngine` sem acionar GPU pesada nem ASR.

#### Stage 2 — Deep Path (Limpeza Vocal e Comitê Dual-ASR)
- **Separação vocal adaptativa:**
  - Nível 1 (padrão): `vocals_mel_band_roformer.ckpt` (stem puro, sem pós-processamento destrutivo).
  - Nível 2 (condicional): `BS-RoFormer` / blend ensemble 50/50 acionado apenas se o Nível 1 produzir baixa confiança ou divergência severa.
- **Singing-Aware Segmentation:** segmentação guiada pela energia RMS do próprio stem vocal isolado (padding `0.3–0.5s`, janelas de até `20–25s`), substituindo VADs de fala que descartam canto.
- **Comitê Dual-ASR em processos isolados (via `ComputeWorker` — Colab inicialmente, local futuramente):**
  - `Whisper large-v3` (`faster-whisper`): `word_timestamps=True`, `condition_on_previous_text=False`, `beam_size=5`. Exporta probabilidade por palavra, `avg_logprob`, `no_speech_prob` e `compression_ratio` (anti-loop).
  - `Qwen3-ASR-1.7B`: segunda hipótese independente especializada em voz cantada.
- **`TranscriptFuser`:** alinha temporalmente Whisper × Qwen gerando janelas com 4 atributos ortogonais:
  - `word_prob_geo` (média geométrica das probabilidades por palavra);
  - `cross_asr_agreement` (concordância lexical **e** fonética entre modelos);
  - `temporal_repetition` (repetições com separação `>= 10s`, com teto para não amplificar erro sistemático);
  - `lexical_distinctiveness` (IDF estimado em corpus PT-BR/EN, penalizando stopwords e clichês).

#### Stage 3 — Motor Independente de Busca e Verificação (`lyric_search_engine`)
Sub-pacote isolado dentro do monorepo, com fachada própria (`identify_from_transcript(transcript_bundle) -> VerificationReport`), zero dependência de PyTorch/FFmpeg/Colab e testável 100% offline.

1. **`QueryPlanner` (3 pistas em ondas + early stopping):**
   - Pista 1: **Consenso Dual-ASR**.
   - Pista 2: **Alta Confiança Acústica** (`word_prob_geo` + repetição distante).
   - Pista 3: **Alta Distintividade** (IDF alto com sanidade morfológica + trechos úteis do Qwen).
   - Onda 1: 5–6 consultas alternadas + 1–2 pares distantes; se já atingir `CONFIRMED`, encerra.
   - Onda 2 (condicional): 4–6 consultas relaxadas (sem aspas, variantes do Qwen, fontes secundárias).
2. **`SearchFederation` (open-source first + resiliência):**
   - **SearXNG local** (dorking `site:letras.mus.br`, `site:vagalume.com.br`, `site:genius.com`) protegido por Cache SQLite, Token Bucket com jitter e Circuit Breaker.
   - **Índice Local Incremental** (`SQLite FTS5` + códigos fonéticos): latência `< 10ms`, offline, alimentado por toda letra já coletada.
   - **APIs gratuitas plugáveis:** Vagalume (BR) e Genius (global/indie/rap).
   - **Adapters opcionais prontos (não obrigatórios):** Serper.dev / Brave Search API.
   - Fusão de candidatos via **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF}(c) = \sum_{q \in Q} \sum_{p \in P} \frac{w_{q,p}}{k + \text{rank}_{q,p}(c)}$$
3. **`LyricsFetcher`:** baixa e normaliza a letra completa dos Top-K candidatos (cache persistente em SQLite), produzindo tokens lexicais e códigos fonéticos (**Metaphone PT-BR** via `pymetaphone-br` + **Double Metaphone EN**).
4. **`DeepLyricVerifier`:** confronta a letra completa de cada candidato contra **toda** a transcrição (incluindo trechos fracos):
   - $E_{\text{lex}}$: overlap de n-gramas (2–5 palavras) ponderado por tamanho, IDF e `word_prob`.
   - $E_{\text{phon}}$: alinhamento local **Smith-Waterman** sobre sequências fonéticas + `rapidfuzz` (recupera trocas fonéticas como `"coração gentil"` ↔ `"coração sentir"`).
   - $E_{\text{temp}}$: cobertura em regiões temporais distintas (`Δt >= 12s`) e monotonicidade (ordem áudio ≈ ordem letra).
   - $E_{\text{corr}}$: corroboração multi-ASR e multi-fonte.

#### Stage 4 — `DecisionEngine` (3 Estados e Limiares Adaptativos)

| Regime Detectado | Critério `CONFIRMED` | Critério `CANDIDATES` (Top-3) | Quando `UNIDENTIFIED` |
|---|---|---|---|
| **Fast Path (Fingerprint)** | Match oficial forte / offsets consistentes (bruto ou stem BandIt) | Match fraco/parcial → também envia ao Deep Path | Sem match → encaminha ao Deep Path |
| **Áudio Longo ($\ge 45\text{s}$) via Letras** | $S_1 \ge \theta_{\text{high}}$, margem $S_1 / \max(S_2, \epsilon) \ge 1.6$ e cobertura $\ge 2$ regiões temporais ($\Delta t \ge 12\text{s}$) | $S_1 \ge \theta_{\text{mid}}$ (mesmo com margem apertada ou 1 região forte não trivial) | $S_1 < \theta_{\text{mid}}$ ou apenas frase genérica de baixíssimo IDF |
| **Clipe Curto ($< 45\text{s}$, Shorts/Reels)** | $S_1 \ge \theta_{\text{short\_high}}$, margem $\ge 1.8$ e (IDF alto ou consenso Dual-ASR + alinhamento fonético denso) | $S_1 \ge \theta_{\text{short\_mid}}$ com ao menos 1 janela distintiva ou 2 linhas consecutivas alinhadas | Apenas 1 frase clichê ou fragmentos desconexos |
| **Muito Ruidoso / Baixa Concordância ASR** | Alinhamento fonético + lexical consistente em $\ge 3$ trechos ordenados com margem $\ge 2.0$ | 1–3 candidatos explicando $\ge 2$ trechos foneticamente compatíveis acima do acaso | Ruído, instrumental puro ou alucinações puras |

> Os valores numéricos de $\theta$ serão calibrados empiricamente na **Fase 5** sobre o Golden Dataset (curva Risco-Cobertura com meta de `Precision@Confirmed >= 95%` e `Recall@Top3` maximizado).

---

## 4. Estrutura Alvo de Diretórios

```text
MusicIdentifier/
├── docs/                                  # Documentação viva (arquitetura, ADRs e fases)
├── iniciar_colab.bat                      # Provisiona/reutiliza e valida runtime GPU no Colab
├── encerrar_colab.bat                     # Encerra sessões ativas no Colab
├── requirements-colab.txt                 # Dependências GPU do runtime Colab
├── scripts/
│   └── colab_healthcheck.py               # Checagem segura de GPU/VRAM/pacotes no Colab
├── pyproject.toml                         # Empacotamento moderno (Fase 1)
├── configs/
│   ├── default.yaml                       # Perfis de execução (fast, balanced, deep_live)
│   └── thresholds.yaml                    # Limiares calibrados da DecisionEngine
├── src/
│   └── music_identifier/
│       ├── domain/                        # Entidades Pydantic, Protocols e políticas puras
│       ├── audio_pipeline/                # Ingestão blind, triagem, segmentação, RoFormer e BandIt
│       ├── transcription/                 # Workers isolados Whisper/Qwen, filtro anti-loop e fuser
│       ├── fingerprinting/                # Adapters shazamio e ACRCloud (opcional)
│       ├── lyric_search_engine/           # Sub-pacote isolado de busca e verificação profunda
│       │   ├── engine.py
│       │   ├── query_planner.py
│       │   ├── phonetic.py
│       │   ├── federation.py
│       │   ├── providers/
│       │   ├── fetcher/
│       │   └── verifier.py
│       ├── decision/                      # DecisionEngine (3 estados) e calibração
│       ├── infra/                         # Cache SQLite, RateLimiter, CircuitBreaker, ComputeWorker
│       ├── orchestration/                 # IdentificationOrchestrator
│       └── interfaces/                    # CLI (Typer) e API (FastAPI opcional)
├── evaluation/                            # Golden Dataset e benchmark runner cego
├── tests/                                 # Testes unitários e de integração (pytest)
└── legacy/                                # Scripts de experimento arquivados (referência)
```
