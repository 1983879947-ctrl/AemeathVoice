@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\launch_aemeath_api.py --open %*
) else if exist "AemeathVoice_Portable\python\python.exe" (
    "AemeathVoice_Portable\python\python.exe" scripts\launch_aemeath_api.py --open %*
) else (
    py -3.11 scripts\launch_aemeath_api.py --open %*
)
if errorlevel 1 (
    echo See docs\INSTALLATION.md for Python 3.11 and model setup.
    pause
    exit /b 1
)
