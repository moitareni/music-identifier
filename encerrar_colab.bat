@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

set "EXIT_CODE=0"
set "MODE=session"
set "SESSAO=music-identifier"

if /I "%~1"=="-h" goto :show_help
if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="/?" goto :show_help

if /I "%~1"=="--all" (
    set "MODE=all"
) else if not "%~1"=="" (
    set "SESSAO=%~1"
)

echo ============================================================
echo   MusicIdentifier - Encerrar Runtime GPU (Google Colab)
echo ============================================================
if "%MODE%"=="all" (
    echo   Alvo: TODAS as sessoes ativas ^(--all^)
) else (
    echo   Alvo: sessao "%SESSAO%"
)
echo ============================================================
echo.

where colab >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Comando 'colab' nao encontrado no PATH.
    echo Instale com: uv tool install google-colab-cli
    set "EXIT_CODE=1"
    goto :finish
)

echo [1/3] Sessoes ativas antes do encerramento:
colab sessions
echo.

if "%MODE%"=="all" (
    echo [2/3] Encerrando todas as sessoes ativas...
    colab stop --all
) else (
    echo [2/3] Encerrando sessao "%SESSAO%"...
    colab stop -s "%SESSAO%"
)
if errorlevel 1 (
    echo [AVISO] 'colab stop' retornou erro. Confira a lista de sessoes abaixo.
    set "EXIT_CODE=1"
)

echo.
echo [3/3] Sessoes ativas apos o encerramento:
colab sessions
echo.
echo ============================================================
if "%EXIT_CODE%"=="0" (
    echo   [OK] Encerramento concluido.
) else (
    echo   [ATENCAO] Verifique manualmente se alguma VM continua ativa.
)
echo ============================================================
goto :finish

:show_help
echo Uso:
echo   encerrar_colab.bat [SESSAO^|--all]
echo.
echo Parametros opcionais:
echo   SESSAO   Nome da sessao Colab a encerrar ^(padrao: music-identifier^)
echo   --all    Encerra todas as sessoes Colab ativas
echo.
echo Exemplos:
echo   encerrar_colab.bat
echo   encerrar_colab.bat meu-teste
echo   encerrar_colab.bat --all
echo.
echo Opcoes:
echo   -h, --help, /?   Exibe esta ajuda sem encerrar nenhuma VM.
set "EXIT_CODE=0"
goto :end

:finish
echo.
echo %CMDCMDLINE% | findstr /I /C:"/c \"\"" >nul
if not errorlevel 1 pause

:end
endlocal & exit /b %EXIT_CODE%
