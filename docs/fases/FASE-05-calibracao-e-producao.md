# Fase 5 — Calibração Empírica, GPU Local e Empacotamento de Produto

## Objetivo

Fechar o ciclo de engenharia de qualidade: ampliar o Golden Dataset com casos reais variados, **calibrar matematicamente os limiares** da `DecisionEngine` (sem números arbitrários), adicionar suporte opcional a **GPU local NVIDIA**, avaliar desempate acústico por preview nos casos de empate técnico e finalizar a experiência de uso (CLI e API opcional).

## Entregas Técnicas

1. **Ampliação do Golden Dataset (`evaluation/`):**
   - Expandir para **20–30 casos cegos reais** cobrindo:
     - Shows ao vivo PT-BR e EN (fáceis e ultra-ruidosos);
     - Música gravada em ambiente com conversa/bar/vlog (Fast Path);
     - Clipes curtos (`< 45s`, Shorts/Reels);
     - Casos negativos / sem música / alucinação pura (para medir taxa de abstenção honesta).
2. **Calibração Empírica de Limiares (`src/music_identifier/decision/calibration.py`):**
   - Otimização dos pesos de $S_{\text{verif}}$ ($E_{\text{lex}}, E_{\text{phon}}, E_{\text{temp}}, E_{\text{corr}}$) e dos limiares por regime ($\theta_{\text{high}}, \theta_{\text{mid}}, \theta_{\text{short\_high}}, \theta_{\text{short\_mid}}$) usando **curva Risco-Cobertura**.
   - Metas: **`Precision@Confirmed >= 95%`**, zero chutes em áudios negativos e **`Recall@Top3` maximizado** na faixa `CANDIDATES`.
   - Gravação versionada dos parâmetros calibrados em `configs/thresholds.yaml`.
3. **Desempate Acústico Opcional por Preview (Stage 3.5):**
   - Acionado somente quando restarem 2–3 candidatos em empate técnico no estado `CANDIDATES`.
   - Comparação harmônica/melódica (Croma CQT + DTW ou `CoverHunter`) entre o áudio original e previews de 30s obtidos de APIs públicas (ex.: Deezer/iTunes).
4. **Suporte a GPU Local (`LocalGPUWorker`):**
   - Segunda implementação do contrato `ComputeWorker` ([ADR-003](../DECISOES-ARQUITETURAIS.md#adr-003-execucao-gpu-abstraida-colab-inicialmente-local-futuramente)) permitindo rodar todo o Stage 2 e BandIt em GPU local NVIDIA, mantendo seleção simples por configuração (`worker: colab | local`).
5. **Interfaces de Produto (`src/music_identifier/interfaces/`):**
   - `cli.py` (Typer + saída legível e `--json` estruturado, exibindo status, evidências alinhadas, motivo de ambiguidade e runtime por estágio).
   - `api.py` (FastAPI opcional) caso deseje consumir o identificador ou o `lyric_search_engine` via HTTP.
6. **Checklist de Hardening e Observabilidade:**
   - Garantir que `encerrar_colab.bat` e o modo CLI avisem/gerenciem sessões Colab abertas.
   - Revisar caching, logs estruturados e documentação final de uso.

## Critérios de Pronto (DoD)

- [x] `ThresholdCalibrator` (curva Risco-Cobertura + `save_thresholds_yaml`), `PreviewTiebreaker` opcional e `LocalGPUWorker` implementados e testados.
- [x] Factory `build_orchestrator` alternando `worker: colab | local` por config sem alterar domínio ou orquestração.
- [x] CLI `music-id` (`identify`, `search-transcript`, `doctor`, `calibrate`) e `api.py` (FastAPI opcional) implementadas e testadas.
- [ ] Ampliação do Golden Dataset para 20–30 casos cegos reais e execução final de `music-id calibrate --write` com os casos novos.
