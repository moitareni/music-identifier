# Fase 4 — Fast Path Acústico (Música Gravada em Ambiente Ruidoso)

## Objetivo

Completar a **arquitetura híbrida** aprovada na [ADR-001](../DECISOES-ARQUITETURAIS.md#adr-001-arquitetura-hibrida-fast-path--deep-path-e-blind-mode), resolvendo em poucos segundos (e sem acionar transcrição/busca de letras) casos em que uma **música gravada** está tocando no ambiente misturada com ruído, trânsito, bar, loja ou fala humana sobreposta (vlogs/vídeos).

## Entregas Técnicas

1. **Separação Fala vs. Música (CASS — `audio_pipeline/separators/bandit_cass.py`):**
   - Integração do modelo open-source **BandIt / BandIt Plus** (dataset *Divide and Remaster*) para separar **Fala / Música / SFX** quando a triagem acústica detectar voz falada sobreposta à música de fundo.
   - Seleção automática de trechos com maior relação música/ruído para envio ao fingerprinter.
2. **Adapters de Fingerprinting (`src/music_identifier/fingerprinting/`):**
   - `shazam_adapter.py`: implementação open-source padrão via **`shazamio`**, executando em múltiplas janelas curtas do áudio bruto e/ou do stem de música isolado pelo BandIt.
   - `acrcloud_adapter.py`: adapter plugável opcional (suporta música gravada e modo *Cover/Humming*), desabilitado sem credenciais ([ADR-002](../DECISOES-ARQUITETURAIS.md#adr-002-estrategia-de-provedores-de-busca-open-source-first-com-adapters-plugaveis)).
3. **Orquestração Híbrida (`src/music_identifier/orchestration/pipeline.py`):**
   - Fluxo completo: `Stage 0 (Ingestão Blind + Triagem)` → `Stage 1 (Fast Path)` → curto-circuito para `DecisionEngine` se match forte → fallback automático para `Stage 2 (Deep Path)` → `Stage 3 (lyric_search_engine)` → `Stage 4 (DecisionEngine)`.
   - Quando o Fast Path produzir **match fraco ou parcial**, encaminha o áudio também ao Deep Path e permite ao `DecisionEngine` fazer confirmação cruzada.
   - Opção de perfil (`--profile fast`, `balanced`, `deep_live`) para controlar latência/custo.

## Critérios de Pronto (DoD)

- [x] Separação fala/música (`BandItCASSSeparator` + `select_fingerprint_windows`/`slice_wav_window` + tarefa `separate_cass` em `colab_task_runner.py`) implementada e testada.
- [x] Adapters de fingerprinting (`ShazamFingerprinter` via `shazamio` e `ACRCloudFingerprinter` HTTP HMAC-SHA1) e `FastPathRunner` implementados e testados com mocks.
- [x] `IdentificationOrchestrator` híbrido com perfis `fast`, `balanced` e `deep_live`, curto-circuito, confirmação cruzada híbrida e fallback automático implementados e testados.
- [ ] Validação ao vivo em áudio real de bar/carro/vlog com `shazamio` instalado — pendente de teste manual com mídia real.
