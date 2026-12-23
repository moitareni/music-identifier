# Como contribuir

Toda contribuição é muito bem-vinda — seja corrigindo um bug, melhorando a fonética PT-BR/EN, adicionando um novo provedor de busca ou colocando mais casos no benchmark cego!

## Fluxo rápido

1. Crie uma branch a partir da `main`.
2. Instale as dependências de desenvolvimento:
   ```powershell
   uv sync --extra dev --extra search --extra cli
   ```
3. *(Recomendado)* Ative os hooks locais de lint e detecção de segredos:
   ```powershell
   uv tool install pre-commit
   pre-commit install
   pre-commit install --hook-type pre-push
   ```
4. Antes de abrir o Pull Request, rode o checklist local:
   ```powershell
   uv run ruff check src tests evaluation scripts
   uv run mypy src
   uv run pytest -v
   uv run python evaluation/run_benchmark.py --mode offline
   ```

## Regras importantes do projeto

- **Blind Mode é inegociável:** nunca use título, descrição ou nome de arquivo como pista de identificação.
- **Respeite as fronteiras arquiteturais:** `domain/` permanece puro (sem I/O ou ML) e `lyric_search_engine/` não pode importar áudio, GPU ou ASR. Os testes via AST validam isso automaticamente.
- **Nunca faça commit de segredos, vídeos, áudios ou bancos SQLite:** coloque chaves apenas no `.env` local (baseado no `.env.example`).
- **Mudou comportamento ou limiar?** Rode o benchmark cego e comente os números no PR.
