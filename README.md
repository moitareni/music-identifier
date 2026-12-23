# MusicIdentifier

Identifica qual música está tocando em vídeos ou áudios barulhentos, como gravações de show ao vivo, bares ou clipes com gente falando por cima.

O sistema olha só para o áudio. Título, descrição e nome do arquivo são removidos logo na entrada, então o resultado vem sempre do que está tocando.

## Como funciona

O projeto tenta dois caminhos, do mais rápido para o mais pesado:

1. **Caminho rápido (música gravada no ambiente):** se a música for uma gravação de estúdio tocando num alto-falante, ele tenta limpar a conversa por cima e reconhecer em segundos via Shazam (`shazamio`, ou `ACRCloud` se você configurar).
2. **Caminho completo (show ao vivo ou áudio muito sujo):** quando o Shazam não acha, ele separa a voz dos instrumentos com **Mel-Band RoFormer**, transcreve usando dois modelos (`Whisper large-v3` e `Qwen3-ASR-1.7B`) e procura a letra comparando os trechos ouvidos com as letras completas dos candidatos (aceitando inclusive palavras parecidas quando a transcrição erra um pouco).

![Fluxo de funcionamento do MusicIdentifier](docs/assets/fluxo.svg)

No final, a resposta sai em um de três estados:

- **confirmed:** achou uma música com boa margem sobre as outras e provas em mais de um trecho.
- **candidates:** não dá para cravar, então mostra os 3 melhores candidatos para você conferir.
- **unidentified:** não encontrou nada confiável e prefere não chutar.

## Arquitetura (por cima)

As partes ficam separadas em camadas para dar para trocar um modelo, um buscador ou onde a GPU roda sem mexer no resto do código.

![Arquitetura simplificada do MusicIdentifier](docs/assets/arquitetura.svg)

Onde cada parte roda por padrão:

- **No seu PC:** FFmpeg, triagem, `shazamio`, busca e verificação das letras.
- **No Google Colab (ou na sua GPU NVIDIA, se preferir):** separação vocal, Whisper e Qwen3-ASR. Cada modelo roda em um processo separado para não travar a memória da GPU.

## Como usar

### Requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- FFmpeg no PATH
- Opcionais, conforme o que você for usar:
  - [Google Colab CLI](https://pypi.org/project/google-colab-cli/) (`colab`) para rodar os modelos pesados no Colab
  - SearXNG local em `http://127.0.0.1:8888` para buscar letras na web (`site:letras.mus.br`)

### Instalação

```powershell
git clone https://github.com/SEU_USUARIO/MusicIdentifier.git
cd MusicIdentifier

uv sync --extra dev --extra search --extra cli --extra fingerprint
```

Se quiser usar chaves opcionais (Vagalume, Genius, Serper, Brave ou ACRCloud), copie o arquivo de exemplo e preencha no `.env`:

```powershell
copy .env.example .env
```

### Conferir o ambiente

```powershell
uv run music-id doctor
```

Esse comando mostra o que já está pronto na sua máquina (FFmpeg, sessão do Colab, GPU local, SearXNG, `shazamio`).

### Comandos principais

```powershell
# Identificar um vídeo ou áudio (tenta Shazam primeiro e vai para o caminho completo se precisar)
uv run music-id identify caminho/do/video.mp4 --profile balanced

# Só caminho rápido (mais leve, bom para música gravada em bar ou vlog)
uv run music-id identify caminho/do/video.mp4 --profile fast

# Ir direto para o caminho completo (bom para show ao vivo)
uv run music-id identify caminho/do/video.mp4 --profile deep_live --lang pt

# Saída em JSON
uv run music-id identify caminho/do/video.mp4 --json

# Testar busca e verificação usando uma transcrição já salva (sem GPU)
uv run music-id search-transcript evaluation/fixtures/show2_bullet_bane_sentir.json --mode offline

# Rodar o benchmark offline e checar limiares
uv run python evaluation/run_benchmark.py --mode offline
uv run music-id calibrate
```

### Usando com o Google Colab (Windows)

```bat
:: Sobe a sessão (tenta L4 e cai para T4 se não houver L4), instala as dependências e testa a GPU
iniciar_colab.bat

:: Desliga a sessão quando terminar para não gastar créditos
encerrar_colab.bat
```

Também dá para passar a GPU e o nome da sessão:

```bat
iniciar_colab.bat T4 meu-teste
encerrar_colab.bat meu-teste
encerrar_colab.bat --all
```

Para rodar na sua própria GPU NVIDIA em vez do Colab, instale os pacotes de `requirements-colab.txt` com PyTorch CUDA no ambiente local e troque `worker: colab` por `worker: local` em `configs/default.yaml`.

## Estrutura do repositório

```text
MusicIdentifier/
├── src/music_identifier/
│   ├── domain/                 # Tipos, contratos e regras puras
│   ├── audio_pipeline/         # Ingestão sem metadados, triagem, cortes e separação
│   ├── transcription/          # Whisper, Qwen3-ASR, filtro de lixo e fusão
│   ├── fingerprinting/         # ShazamIO, ACRCloud e desempate por preview
│   ├── lyric_search_engine/    # Motor isolado de busca e verificação de letras
│   ├── decision/               # Decisão em 3 estados e calibração de limiares
│   ├── orchestration/          # Junta tudo em um fluxo só
│   ├── infra/                  # Cache SQLite, rate limit, workers Colab/local
│   └── interfaces/             # CLI (music-id) e API FastAPI opcional
├── configs/                    # default.yaml e thresholds.yaml
├── evaluation/                 # Casos de teste e script de benchmark
├── scripts/                    # Healthcheck e runner isolado para GPU
├── docs/                       # Arquitetura detalhada, ADRs e fases
├── tests/unit/                 # Testes unitários e de fronteira
├── legacy/                     # Scripts antigos de experimento (só referência)
├── iniciar_colab.bat           # Sobe e prepara a sessão no Colab
├── encerrar_colab.bat          # Encerra sessões no Colab
└── requirements-colab.txt      # Dependências da VM do Colab
```

## Documentação extra

- [docs/README.md](docs/README.md): índice da documentação
- [docs/ARQUITETURA.md](docs/ARQUITETURA.md): arquitetura detalhada
- [docs/DECISOES-ARQUITETURAIS.md](docs/DECISOES-ARQUITETURAIS.md): decisões de projeto (ADRs)
- [docs/fases/](docs/fases/): registro das 5 fases de desenvolvimento
- [CONTRIBUTING.md](CONTRIBUTING.md): como rodar testes e contribuir
- [SECURITY.md](SECURITY.md): política de segurança

## Licença

[MIT](LICENSE)
