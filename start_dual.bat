@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 scripts\aemeath_dual.py --interactive %*
) else (
    py -3.11 -X utf8 scripts\aemeath_dual.py --interactive %*
)
if errorlevel 1 pause
endlocal
