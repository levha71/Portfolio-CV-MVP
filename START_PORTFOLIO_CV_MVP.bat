@echo off
setlocal
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONPATH=%~dp0
set PYTHONUTF8=1
set "PORTFOLIO_PYTHON=%~dp0runtime\python.exe"
if not exist "%PORTFOLIO_PYTHON%" set "PORTFOLIO_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PORTFOLIO_PYTHON%" (
  echo Run SETUP_PORTFOLIO_CV_MVP.bat first.
  pause
  exit /b 1
)
"%PORTFOLIO_PYTHON%" -s -B "%~dp0scripts\run.py" start %*
if errorlevel 1 pause
