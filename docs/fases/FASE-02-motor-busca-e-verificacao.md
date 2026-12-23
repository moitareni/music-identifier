# Fase 2 — Motor Independente de Busca e Verificação (`lyric_search_engine`) + `DecisionEngine`

## Objetivo

Entregar o componente de **maior retorno imediato** sem depender de GPU: o sub-pacote isolado `lyric_search_engine` (conforme [ADR-005](../DECISOES-ARQUITETURAIS.md#adr-005-empacotamento-do-lyric_search_engine-como-sub-pacote-isolado-no-monorepo)) e a `DecisionEngine` de 3 estados (`CONFIRMED`, `CANDIDATES`, `UNIDENTIFIED`), garantindo que candidatos corretos presentes no Top-K sejam promovidos via verificação profunda de letra completa (lexical + fonética).

## Entregas Técnicas

1. **Perfis Linguísticos e Fonética (`lyric_search_engine/phonetic.py`):**
   - `LanguageProfileRegistry` focado inicialmente em **PT-BR** e **EN** ([ADR-004](../DECISOES-ARQUITETURAIS.md#adr-004-idiomas-prioritarios-pt-br-e-en)).
   - Normalização de texto, stopwords, lista de alucinações comuns do Whisper e heurística de IDF lexical.
   - Codificação fonética PT-BR (`pymetaphone-br`) e EN (`Double Metaphone`).
   - Alinhador local **Smith-Waterman** sobre sequências fonéticas + distância via `rapidfuzz` (para capturar erros como `"coração gentil"` ↔ `"coração sentir"` e `"controle"` ↔ `"controlar"`).
2. **Planejador de Consultas Adaptativo (`query_planner.py`):**
   - Evolução das lanes alternadas de `fragmentos_confiaveis.py` para **3 pistas**:
     1. Consenso Dual-ASR (quando disponível);
     2. Alta confiança acústica (`word_prob_geo` + repetição distante);
     3. Alta distintividade lexical (IDF + trechos úteis alternativos).
   - Execução em **ondas**:
     - **Onda 1:** 5–6 consultas alternadas + 1–2 pares distantes (`"A" "B" site:letras.mus.br`). Se já atingir `CONFIRMED`, **early stopping**.
     - **Onda 2 (condicional):** 4–6 consultas relaxadas (sem aspas em 1 palavra incerta, variantes fonéticas/Qwen, fontes secundárias).
3. **Federação Multi-Fonte Resiliente (`federation.py` e `providers/`):**
   - **Provedores ativos por padrão (open-source/gratuito — [ADR-002](../DECISOES-ARQUITETURAIS.md#adr-002-estrategia-de-provedores-de-busca-open-source-first-com-adapters-plugaveis)):**
     - `searxng_provider.py`: dorking `site:letras.mus.br`, `site:vagalume.com.br`, `site:genius.com`, com Cache SQLite, Token Bucket com jitter e Circuit Breaker (interrompe limpo diante de 429/CAPTCHA).
     - `local_index_provider.py`: índice local incremental (`SQLite FTS5` + códigos fonéticos) para consulta offline `< 10ms`.
   - **Adapters complementares/plugáveis prontos (desabilitados sem chave):**
     - `vagalume_provider.py` (catálogo BR, busca por trecho);
     - `genius_provider.py` (global, indie, rap);
     - `serper_provider.py` e `brave_provider.py` (APIs SERP opcionais sem CAPTCHA).
   - Normalização de identidade canônica `(artist_norm, track_norm)` e fusão via **Reciprocal Rank Fusion (RRF)** focada em **Recall máximo** (Top 10–15).
4. **Coleta e Normalização de Letras (`fetcher/`):**
   - Parsers modulares: `letras_fetcher.py`, `vagalume_fetcher.py`, `genius_fetcher.py`.
   - Limpeza de HTML, cabeçalhos, anotações (`[Refrão]`, `[Verso 1]`) e traduções.
   - Persistência em cache SQLite + indexação automática no `local_index_provider`.
5. **Verificador Profundo (`verifier.py` — `DeepLyricVerifier`):**
   - Avalia cada candidato do Top-K contra **toda** a transcrição (incluindo trechos fracos que não viraram consulta), combinando:
     - $E_{\text{lex}}$: overlap de n-gramas (2–5 palavras) ponderado por tamanho, IDF e `word_prob`;
     - $E_{\text{phon}}$: alinhamento local Smith-Waterman fonético + `rapidfuzz`;
     - $E_{\text{temp}}$: cobertura em regiões temporais distintas (`Δt >= 12s`) e monotonicidade (ordem no áudio ≈ ordem na letra);
     - $E_{\text{corr}}$: corroboração multi-ASR e multi-fonte.
6. **Fachada Pública (`engine.py`):**
   - API única `identify_from_transcript(transcript_bundle) -> VerificationReport`, sem acoplamento a áudio/GPU.
7. **Motor de Decisão (`src/music_identifier/decision/engine.py`):**
   - Classificação em `CONFIRMED`, `CANDIDATES` (Top-3 + motivo da ambiguidade) e `UNIDENTIFIED` (diagnóstico honesto), respeitando o regime detectado (`long`, `short`, `noisy`).

## Critérios de Pronto (DoD)

- [x] Testes unitários offline (com fixtures e mocks) cobrindo `phonetic.py`, `query_planner.py`, RRF, `CircuitBreaker`, `DeepLyricVerifier` e `DecisionEngine`.
- [x] `lyric_search_engine` passa em teste de fronteira arquitetural (zero imports de `audio_pipeline`, `transcription`, `fingerprinting`, `torch`, `faster_whisper`).
- [x] Benchmark sobre os casos históricos (sem GPU):
  - *Bullet Bane — Sentir* (`show2`) classificado como `CONFIRMED` (Top-1 OK, Top-3 OK);
  - Recuperação do `show1` com *Bullet Bane — Sentir* no Top-3 graças aos fragmentos salvos do Qwen (`"Não quero controlar."`);
  - Zero falsos positivos (`CONFIRMED` errado) nos casos `show3`, `show4` e `show1_whisper_v2_hallucination` (obs.: Magnólia Caru e calibração numérica entram na Fase 5).
