@echo off
rem Entry point of the Windows Scheduled Task "VLI_FM_Probe".
rem Runs src\fm_probe.py (resumable, single-instance) and appends its output to runs\fm_probe\task.log.
rem Exits at once when runs\fm_probe\ALL_DONE exists. Model caches stay on F: (C: is nearly full).
if exist ".\runs\fm_probe\ALL_DONE" exit /b 0
cd /d ".\src"
set PYTHONUNBUFFERED=1
set HF_HOME=.\models_cache\hf
rem Token stays where "hf auth login" writes it, not under HF_HOME.
set HF_TOKEN_PATH=C:\Users\<user>\.cache\huggingface\token
set TORCH_HOME=.\models_cache\torch
if not exist ".\runs\fm_probe" mkdir ".\runs\fm_probe"
"C:\ProgramData\Anaconda3\envs\mamba_final\python.exe" -u fm_probe.py >> ".\runs\fm_probe\task.log" 2>&1
