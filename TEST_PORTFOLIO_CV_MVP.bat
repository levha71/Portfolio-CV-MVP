@echo off
setlocal
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONPATH=%~dp0
set PYTHONUTF8=1
if not exist "data\local" mkdir "data\local"
"%~dp0runtime\python.exe" -s -B -m pytest -q -p no:cacheprovider --basetemp=data/local/pytest-bat tests
if errorlevel 1 pause
