@echo off
rem Entry point of the Windows Scheduled Task "VLI_Pipeline_Master".
rem Runs src\master.py (resumable, single-instance) and appends its output to runs\master_task.log.
cd /d ".\src"
set PYTHONUNBUFFERED=1
"C:\ProgramData\Anaconda3\envs\mamba_final\python.exe" master.py >> ".\runs\master_task.log" 2>&1
