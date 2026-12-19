@echo off
title Shakti Goddess AI - Offline Local Chat
cd /d "%~dp0"

set PY_CMD=python
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python is not installed or not in PATH.
        echo Please install Python 3.10+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set PY_CMD=py
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

set VENV_PY=.venv\Scripts\python.exe

"%VENV_PY%" -c "import torch, numpy" >nul 2>nul
if errorlevel 1 (
    echo.
    echo First-time setup: installing light CPU PyTorch ^(~180 MB^)...
    echo Please wait 1-3 minutes. Next time it will open in 2 seconds!
    echo.
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    "%VENV_PY%" -m pip install numpy
    if errorlevel 1 (
        echo [ERROR] Could not install PyTorch. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

if exist "checkpoints\goddess_qwen25_05b\config.json" (
    "%VENV_PY%" -c "import transformers, safetensors" >nul 2>nul
    if errorlevel 1 (
        echo.
        echo Installing transformers for Fine-Tuned Shakti Goddess AI v0.2...
        echo.
        "%VENV_PY%" -m pip install transformers safetensors accelerate
        if errorlevel 1 (
            echo [ERROR] Could not install transformers. Check your internet connection and try again.
            pause
            exit /b 1
        )
    )
    echo ==================================================
    echo   Shakti Goddess AI v0.2 ^(Fine-Tuned Qwen2.5-0.5B^)
    echo   Model : checkpoints\goddess_qwen25_05b
    echo   URL   : http://127.0.0.1:7860
    echo ==================================================
    echo Starting fluent offline Goddess AI... Browser will open automatically!
    echo.
    "%VENV_PY%" inference\web_app_goddess.py --model-dir "checkpoints\goddess_qwen25_05b" --host 127.0.0.1 --port 7860 --open-browser
    pause
    exit /b 0
)

set CHECKPOINT=checkpoints\dpo_v1_25m.pt
if not exist "%CHECKPOINT%" set CHECKPOINT=checkpoints\dpo_mini.pt

set TOKENIZER=tokenizer\tokenizer_v1_25m.json
if not exist "%TOKENIZER%" set TOKENIZER=tokenizer\tokenizer.json

echo ==================================================
echo   Shakti Mini GPT - From-Scratch Educational Engine
echo   Checkpoint: %CHECKPOINT%
echo   Tokenizer : %TOKENIZER%
echo   URL       : http://127.0.0.1:7860
echo ==================================================
echo Starting server... Browser will open automatically once ready!
echo.

"%VENV_PY%" inference\web_app.py --checkpoint "%CHECKPOINT%" --tokenizer "%TOKENIZER%" --host 127.0.0.1 --port 7860 --open-browser
pause
