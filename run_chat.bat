@echo off
title Shakti Mini GPT - Offline Local Chat
cd /d "%~dp0"

set CHECKPOINT=checkpoints\dpo_v1_25m.pt
if not exist "%CHECKPOINT%" set CHECKPOINT=checkpoints\dpo_mini.pt

set TOKENIZER=tokenizer\tokenizer_v1_25m.json
if not exist "%TOKENIZER%" set TOKENIZER=tokenizer\tokenizer.json

echo ==================================================
echo   Shakti Mini GPT - Tactical Martial Arts Goddess
echo   Checkpoint: %CHECKPOINT%
echo   Tokenizer : %TOKENIZER%
echo   URL       : http://127.0.0.1:7860
echo ==================================================

start "" http://127.0.0.1:7860
python inference\web_app.py --checkpoint "%CHECKPOINT%" --tokenizer "%TOKENIZER%" --host 127.0.0.1 --port 7860
pause
