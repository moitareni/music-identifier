# Política de Segurança

Obrigado por ajudar a manter o **MusicIdentifier** seguro!

## Versões suportadas

| Versão | Suporte a correções de segurança |
|---|---|
| `0.1.x` (branch principal) | Sim |

## Como reportar uma vulnerabilidade

Por favor, **não abra uma issue pública** para falhas de segurança.

Use o recurso **Private Vulnerability Reporting** do GitHub:
1. Vá até a aba **Security** deste repositório.
2. Clique em **Advisories** → **Report a vulnerability**.
3. Descreva o problema, os passos para reproduzir e o impacto estimado.

## Práticas de segurança do projeto

- **Sem segredos no repositório:** todas as chaves opcionais (`MUSIC_ID_*`) são lidas exclusivamente de variáveis de ambiente (veja [`.env.example`](.env.example)).
- **Subprocessos sem shell:** chamadas a `ffmpeg`, `colab` e workers isolados usam listas de argumentos em `subprocess.run(..., shell=False)`.
- **Blind Mode:** metadados embutidos em vídeos/áudios são removidos na ingestão (`-map_metadata -1`) e o modelo `AudioInput` bloqueia campos extras (`extra="forbid"`).
- **Resiliência de rede:** provedores externos usam `TokenBucketRateLimiter` com jitter, cache SQLite e `CircuitBreaker` para evitar rajadas e falhas em cascata.
- **Processamento de mídia não confiável:** ao rodar o `music-id identify` em arquivos vindos de terceiros, execute-o em ambiente atualizado (FFmpeg recente) e com atenção ao uso de disco/VRAM.
- **Google Colab:** nunca compartilhe seu arquivo `~/.colab-cli-oauth-config.json` nem tokens OAuth/ADC; rode sempre `encerrar_colab.bat` ao terminar.
