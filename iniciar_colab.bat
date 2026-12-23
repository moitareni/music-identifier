@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

set "EXIT_CODE=0"
set "GPU=L4"
set "GPU_FORCED=0"
set "SESSAO=music-identifier"
set "SCRIPT_DIR=%~dp0"
set "REQ_FILE=%SCRIPT_DIR%requirements-colab.txt"
set "HEALTHCHECK=%SCRIPT_DIR%scripts\colab_healthcheck.py"

if /I "%~1"=="-h" goto :show_help
if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="/?" goto :show_help

if not "%~1"=="" (
    set "GPU=%~1"
    set "GPU_FORCED=1"
)
if not "%~2"=="" (
    set "SESSAO=%~2"
)

echo ============================================================
echo   MusicIdentifier - Iniciar Runtime GPU (Google Colab)
echo ============================================================
echo   Sessao: %SESSAO%
echo   GPU:    %GPU%
echo ============================================================
echo.

where colab >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Comando 'colab' nao encontrado no PATH.
    echo Instale com: uv tool install google-colab-cli
    echo   ou:         pip install google-colab-cli
    set "EXIT_CODE=1"
    goto :finish
)

if not exist "%REQ_FILE%" (
    echo [ERRO] Arquivo de dependencias nao encontrado: %REQ_FILE%
    set "EXIT_CODE=1"
    goto :finish
)

if not exist "%HEALTHCHECK%" (
    echo [ERRO] Script de healthcheck nao encontrado: %HEALTHCHECK%
    set "EXIT_CODE=1"
    goto :finish
)

echo [1/4] Verificando se a sessao "%SESSAO%" ja esta ativa...
colab status -s "%SESSAO%" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Sessao "%SESSAO%" ja existe e sera reutilizada.
    goto :install_deps
)

echo [INFO] Criando nova sessao "%SESSAO%" com GPU %GPU%...
colab new -s "%SESSAO%" --gpu %GPU%
if errorlevel 1 (
    if "%GPU_FORCED%"=="0" if /I "%GPU%"=="L4" (
        echo.
        echo [AVISO] Falha ao alocar GPU L4. Tentando fallback automatico para T4...
        set "GPU=T4"
        colab new -s "%SESSAO%" --gpu T4
        if errorlevel 1 (
            echo.
            echo [ERRO] Falha ao criar sessao Colab ^(L4 e T4^).
            echo Verifique sua autenticacao com:
            echo   colab sessions
            echo   colab whoami
            set "EXIT_CODE=1"
            goto :finish
        )
    ) else (
        echo.
        echo [ERRO] Falha ao criar sessao Colab com GPU %GPU%.
        echo Verifique quota e autenticacao com:
        echo   colab sessions
        echo   colab whoami
        set "EXIT_CODE=1"
        goto :finish
    )
)

:install_deps
echo.
echo [2/4] Instalando dependencias de requirements-colab.txt...
colab install -s "%SESSAO%" -r "%REQ_FILE%"
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias no Colab.
    set "EXIT_CODE=1"
    goto :finish
)

echo.
echo [3/4] Executando healthcheck remoto ^(GPU/VRAM/FFmpeg/pacotes^)...
colab exec -s "%SESSAO%" -f "%HEALTHCHECK%"
if errorlevel 1 (
    echo [ERRO] Healthcheck remoto reportou falha.
    set "EXIT_CODE=1"
    goto :finish
)

echo.
echo [4/4] Status final da sessao:
colab status -s "%SESSAO%"
echo.
echo ============================================================
echo   [PRONTO] Sessao "%SESSAO%" ^(%GPU%^) preparada com sucesso.
echo   LEMBRETE: rode encerrar_colab.bat ao finalizar para evitar
echo   consumo ocioso de compute units no Google Colab.
echo ============================================================
goto :finish

:show_help
echo Uso:
echo   iniciar_colab.bat [GPU] [SESSAO]
echo.
echo Parametros opcionais:
echo   GPU      Variante de GPU do Colab: L4, T4, G4, A100, H100 ^(padrao: L4^)
echo            Se o padrao L4 falhar, tenta fallback automatico para T4.
echo   SESSAO   Nome da sessao Colab ^(padrao: music-identifier^)
echo.
echo Exemplos:
echo   iniciar_colab.bat
echo   iniciar_colab.bat T4
echo   iniciar_colab.bat L4 meu-teste
echo.
echo Opcoes:
echo   -h, --help, /?   Exibe esta ajuda sem alocar VM.
set "EXIT_CODE=0"
goto :end

:finish
echo.
echo %CMDCMDLINE% | findstr /I /C:"/c \"\"" >nul
if not errorlevel 1 pause

:end
endlocal & exit /b %EXIT_CODE%
