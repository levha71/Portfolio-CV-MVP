@echo off
setlocal
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONPATH=%~dp0
set PYTHONUTF8=1
if not exist "data\local" mkdir "data\local"
set "PORTFOLIO_PYTHON=%~dp0runtime\python.exe"
if not exist "%PORTFOLIO_PYTHON%" set "PORTFOLIO_PYTHON=%~dp0.venv\Scripts\python.exe"
"%PORTFOLIO_PYTHON%" -s -B -m pytest -q -p no:cacheprovider --basetemp=data/local/pytest-bat tests
if errorlevel 1 pause
