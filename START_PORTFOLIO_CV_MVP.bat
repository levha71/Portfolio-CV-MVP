@echo off
setlocal
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONPATH=%~dp0
set PYTHONUTF8=1
"%~dp0runtime\python.exe" -s -B "%~dp0scripts\run.py" start %*
if errorlevel 1 pause
