@echo off
cd /d "%~dp0"
if exist repo cd repo
set PY=python
python -V >nul 2>nul || set PY=py
%PY% -V >nul 2>nul || (echo Install Python first: https://www.python.org/downloads/ & pause & exit /b)
start "" http://localhost:8134/app/
%PY% pick\serve.py
pause
