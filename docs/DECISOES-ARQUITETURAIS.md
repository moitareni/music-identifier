# Decisões Arquiteturais (ADRs)

Registro formal das decisões aprovadas em 2026-12-21 para orientar todas as fases de implementação do **MusicIdentifier**.

---

## ADR-001: Arquitetura Híbrida (Fast Path + Deep Path) e Blind Mode

- **Status:** Aprovado
- **Data:** 2026-12-21
- **Contexto:** O projeto lida com dois regimes físicos distintos de "música no ambiente com ruído": (a) gravações de estúdio tocando em alto-falante/bar/vlog/TV misturadas com ruído ou conversa; e (b) shows ao vivo, versões acústicas, covers ou gravações severamente degradadas. Apenas uma rota baseada em transcrição de letras desperdiça tempo/GPU no caso (a), enquanto apenas fingerprinting falha no caso (b).
- **Decisão:**
  1. Adotar uma pipeline híbrida com **Fast Path acústico** (CASS `BandIt` + fingerprinting plugável) antes de acionar o **Deep Path** (separação vocal Mel-Band RoFormer + Dual-ASR isolado + busca/verificação de letras).
  2. Tornar o **Blind Mode** (descarte de título, descrição e metadados de vídeo/arquivo) uma invariante arquitetural imposta já no Stage 0.
- **Consequências:**
  - (+) Áudios de playback em ambiente ruidoso podem ser resolvidos em poucos segundos sem GPU pesada.
  - (+) Shows ao vivo e covers mantêm a rota robusta de letras + fonética.
  - (−) Maior número de estágios para orquestrar, mitigado por contratos claros e entrega incremental (Fast Path na Fase 4).

---

## ADR-002: Estratégia de Provedores de Busca (Open-Source First com Adapters Plugáveis)

- **Status:** Aprovado
- **Data:** 2026-12-21
- **Contexto:** O dorking (`"trecho" site:letras.mus.br`) via SearXNG local já provou eficácia real, mas rajadas de consultas causam CAPTCHA/suspensão nos motores upstream. Por outro lado, o usuário prefere priorizar soluções open-source e gratuitas, mantendo a porta aberta para serviços externos se necessários no futuro.
- **Decisão:**
  1. Priorizar **provedores open-source/gratuitos** por padrão:
     - **SearXNG local** protegido por Cache SQLite, Rate Limiter (token bucket com jitter) e Circuit Breaker;
     - **Índice Local Incremental** (`SQLite FTS5` + códigos fonéticos);
     - **APIs gratuitas** de letras (Vagalume e Genius) como complemento opcional quando houver chave.
  2. Definir a interface `SearchProvider` e deixar **adapters plugáveis prontos** para APIs externas (ex.: Serper.dev / Brave Search API e `ACRCloud` no Fast Path), desabilitados por padrão na configuração.
- **Consequências:**
  - (+) Custo zero no fluxo padrão e total controle local/open-source.
  - (+) Troca ou adição de provedor exige apenas configuração e nenhum ajuste no motor de verificação ou decisão.
  - (−) Sob uso intenso, o SearXNG local pode exigir pausas maiores ou fallback temporário para o índice local/APIs complementares.

---

## ADR-003: Execução GPU Abstraída (Colab Inicialmente, Local Futuramente)

- **Status:** Aprovado
- **Data:** 2026-12-21
- **Contexto:** Modelos de separação vocal (`Mel-Band RoFormer`, `BS-RoFormer`, `BandIt`) e transcrição (`Whisper large-v3`, `Qwen3-ASR-1.7B`) exigem GPU CUDA. Atualmente o fluxo utiliza Google Colab, com interesse futuro em suportar também GPU local NVIDIA sem reescrever a pipeline.
- **Decisão:**
  1. Abstrair a execução pesada atrás do contrato `ComputeWorker` (na camada `infra/`).
  2. Implementar primeiro o **`ColabWorker`** (operando via `colab` CLI) e entregar scripts imediatos de conveniência no Windows: [iniciar_colab.bat](../iniciar_colab.bat) e [encerrar_colab.bat](../encerrar_colab.bat), apoiados por [requirements-colab.txt](../requirements-colab.txt) e [scripts/colab_healthcheck.py](../scripts/colab_healthcheck.py).
  3. Garantir isolamento estrito de processo para `Whisper` e `Qwen3-ASR` tanto no Colab quanto no futuro **`LocalGPUWorker`** (Fase 5).
- **Consequências:**
  - (+) Fluxo de trabalho imediato e reproduzível no Colab com um clique/comando.
  - (+) Migração ou operação híbrida (local + Colab) no futuro sem acoplamento no domínio.
  - (−) Requer disciplina de encerrar a VM (`encerrar_colab.bat`) após o uso para evitar gasto ocioso de compute units.

---

## ADR-004: Idiomas Prioritários (PT-BR e EN)

- **Status:** Aprovado
- **Data:** 2026-12-21
- **Contexto:** Os casos de teste e o repertório prioritário do projeto concentram-se em português brasileiro (PT-BR) e inglês (EN). Suporte universal com fonética dedicada para dezenas de idiomas desde o dia 1 adicionaria complexidade sem ganho imediato.
- **Decisão:**
  1. Otimizar normalização lexical, stopwords, listas de alucinação, IDF estimado e codificação fonética para **PT-BR** (`pymetaphone-br`) e **EN** (`Double Metaphone`).
  2. Encapsular as regras linguísticas atrás de um `LanguageProfileRegistry` para permitir adicionar novos idiomas no futuro sem alterar o algoritmo de alinhamento Smith-Waterman ou o `DeepLyricVerifier`.
- **Consequências:**
  - (+) Maior precisão fonética exatamente nos idiomas prioritários.
  - (+) Extensibilidade limpa caso surjam músicas em espanhol, japonês, etc.

---

## ADR-005: Empacotamento do `lyric_search_engine` como Sub-pacote Isolado no Monorepo

- **Status:** Aprovado (recomendação técnica aceita)
- **Data:** 2026-12-21
- **Contexto:** O usuário questionou se o motor de busca e verificação de letras deveria nascer separado em outro repositório/serviço ou isolado dentro do mesmo repositório.
- **Decisão:** Começar com `src/music_identifier/lyric_search_engine/` como um **sub-pacote 100% isolado no mesmo monorepo**, obedecendo às seguintes regras estritas de fronteira:
  - Não importa `audio_pipeline`, `transcription`, `fingerprinting`, `torch`, `faster_whisper` nem `ffmpeg`.
  - Comunica-se apenas com DTOs leves de contrato (`domain/models.py` / `domain/ports.py`) e infraestrutura genérica (`infra/cache.py`, `infra/rate_limit.py`).
  - Expõe fachada pública única (`engine.py`: `identify_from_transcript(...) -> VerificationReport`).
  - Possui suíte própria de testes unitários/integração executáveis offline em segundos.
- **Justificativa:** Evita o overhead prematuro de manter dois repositórios, versionamento cruzado e deploy distribuído enquanto os contratos ainda estão amadurecendo — ao mesmo tempo em que preserva 100% da portabilidade para extrair como pacote PyPI ou microserviço independente quando fizer sentido.
- **Consequências:**
  - (+) Refatoração e testes de ponta a ponta muito mais simples durante as Fases 1–5.
  - (+) Fronteira arquitetural limpa garantida desde o início (fácil de auditar via lint/import rules).
