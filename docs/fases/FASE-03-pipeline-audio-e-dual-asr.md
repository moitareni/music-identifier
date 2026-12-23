# Fase 3 — Pipeline Otimizada de Áudio e Comitê Dual-ASR Isolado

## Objetivo

Construir o **Deep Path (Stage 2)** com separação vocal limpa, segmentação guiada pelo próprio stem vocal, **probabilidade por palavra** real no Whisper e **comitê Dual-ASR em processos isolados** (`Whisper large-v3` + `Qwen3-ASR-1.7B`), eliminando definitivamente o segfault CUDA observado nos testes anteriores — executando inicialmente no Google Colab via `ColabWorker` ([ADR-003](../DECISOES-ARQUITETURAIS.md#adr-003-execucao-gpu-abstraida-colab-inicialmente-local-futuramente)).

## Entregas Técnicas

1. **Ingestão Blind Mode e Triagem (`src/music_identifier/audio_pipeline/`):**
   - `ingest.py`: extração de áudio via FFmpeg removendo metadados e substituindo o nome original por ID opaco antes de entrar no pipeline.
   - `triage.py`: duração, piso de ruído, energia RMS, SNR estimado (prepara a triagem do Fast Path na Fase 4).
   - `segmentation.py`: **Singing-Aware RMS Segmentation** sobre o stem vocal isolado (padding `0.3–0.5s`, janelas máximas de `20–25s`), sem VAD genérico de fala.
2. **Separação Vocal Adaptativa (`audio_pipeline/separators/`):**
   - `mel_roformer.py`: **padrão (Nível 1)** com `vocals_mel_band_roformer.ckpt` (stem puro, sem de-reverb, VoiceFixer, EQ ou compressão agressiva).
   - `bs_roformer.py`: **escalonamento condicional (Nível 2)** com `BS-RoFormer` / ensemble 50/50 acionado apenas quando o Nível 1 gerar baixa confiança ou baixa concordância Dual-ASR.
3. **Workers Dual-ASR em Processos Isolados (`src/music_identifier/transcription/`):**
   - `worker_protocol.py`: execução em `subprocess` isolado (ou chamada remota ao Colab), trocando JSON tipado e evitando que `faster-whisper` (CTranslate2/cuDNN) e `torch`/`qwen-asr` coexistam no mesmo processo.
   - `whisper_adapter.py`: `faster-whisper` (`large-v3`, `beam_size=5`, `condition_on_previous_text=False`, **`word_timestamps=True`**), salvando `{word, start, end, prob}` por palavra e `{avg_logprob, no_speech_prob, compression_ratio}` por segmento. Suporte explícito a `pt`, `en` e detecção automática controlada ([ADR-004](../DECISOES-ARQUITETURAIS.md#adr-004-idiomas-prioritarios-pt-br-e-en)).
   - `qwen_asr_adapter.py`: `Qwen3-ASR-1.7B` (+ `ForcedAligner` opcional) processando os mesmos segmentos RMS.
   - `hallucination_filter.py`: descarte determinístico de loops (`compression_ratio > 2.4` ou repetição contígua anômala) e alucinações clássicas (`"obrigado"`, `"amém"`, `"inscreva-se"`, `"thanks for watching"`).
4. **Fusão de Transcrições (`transcription/fuser.py`):**
   - Alinhamento temporal Whisper × Qwen com comparação **lexical e fonética**.
   - Cálculo de `word_prob_geo`, `cross_asr_agreement`, `temporal_repetition` (separação `>= 10s`, com teto) e `lexical_distinctiveness`.
   - Emite `TranscriptBundle` pronto para o `lyric_search_engine`.
5. **Execução Remota (`src/music_identifier/infra/remote_gpu.py`):**
   - Implementação `ColabWorker` (aderente ao `Protocol ComputeWorker`) utilizando o `colab` CLI (`upload`, `exec`, `download`, `status`), reutilizando a sessão iniciada por [iniciar_colab.bat](../../iniciar_colab.bat).
   - Interface pronta para um transcritor multimodal de nuvem opcional (ex.: Gemini Audio API) apenas como fallback em casos de confiança nula.

## Critérios de Pronto (DoD)

- [x] `iniciar_colab.bat` e `scripts/colab_healthcheck.py` prontos e validados sintaticamente (`py_compile` + `--help`).
- [x] `audio_pipeline` (ingestão Blind com FFmpeg, triagem, `SingingAwareSegmenter`, `MelBandRoFormerSeparator`, `BSRoFormerEnsembleSeparator`) e `ColabWorker` implementados e testados.
- [x] Comitê Dual-ASR em processos isolados (`scripts/colab_task_runner.py`, `WhisperTranscriber` com `word_timestamps=True`, `QwenASRTranscriber`, `HallucinationFilter`, `TranscriptFuser`, `DualASRCommittee`) preservando trechos divergentes úteis e escalonando condicionalmente.
- [x] Tempo total por estágio registrado automaticamente via `PipelineTelemetry`.
- [ ] Execução ponta a ponta em áudio real na sessão Colab GPU (`show1` e `show2`) — validação em runtime GPU pendente quando o usuário iniciar o Colab.
