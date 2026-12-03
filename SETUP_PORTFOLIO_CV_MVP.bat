@echo off
setlocal
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-local-lock.txt
if errorlevel 1 goto failed
echo Portfolio-CV-MVP dependencies installed.
echo Place the three licensed ONNX files in models; see docs\MODELS.md.
echo Then run START_PORTFOLIO_CV_MVP.bat.
exit /b 0
:failed
echo Setup failed. Python 3.12 x64 and internet access are required.
pause
exit /b 1
