# Scripts Legados de Referência

Esta pasta preserva os scripts Python originais dos protótipos experimentais (2026-12-15 a 2026-12-21) **exclusivamente para consulta histórica**.

- **Não fazem parte do pacote ativo** `src/music_identifier/`.
- Os dados de transcrição relevantes foram migrados fielmente para `evaluation/fixtures/`.
- A documentação consolidada da arquitetura atual está em [`docs/`](../docs/README.md).

## Arquivos Arquivados

- `fragmentos_confiaveis.py`: primeira implementação de janelas em lanes alternadas (confiança vs. utilidade).
- `identificar_google.py`: protótipo de dorking `site:letras.mus.br` via SearXNG local.
- `identificar.py`: scoring antigo (rota LRCLIB aposentada).
- `matriz_isolamento.py`: comparação Mel-Band RoFormer vs. BS-RoFormer (com e sem de-crowd/de-reverb).
- `show2.py`: execução combinada Whisper + Qwen3-ASR (origem do segfault que motivou o isolamento por processo).
- `teste_qwen.py`: execução isolada do Qwen3-ASR-1.7B nos stems salvos.
