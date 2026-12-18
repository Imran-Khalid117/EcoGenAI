@echo off
title EcoGenAI - Django Server
cd /d "%~dp0"

echo ===================================================
echo             Starting EcoGenAI Server
echo ===================================================
echo.

if not exist "venv_win\Scripts\python.exe" (
    echo [ERROR] Virtual environment 'venv_win' not found.
    pause
    exit /b 1
)

echo Starting Django server at http://127.0.0.1:8000/ ...
echo Opening default web browser in 2 seconds...
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:8000/"

venv_win\Scripts\python.exe manage.py runserver 127.0.0.1:8000
pause
