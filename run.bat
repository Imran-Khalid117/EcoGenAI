@echo off
title EcoGenAI - Django Server
cd /d "%~dp0"

if exist "EcoGenAI_Project\manage.py" (
    cd "EcoGenAI_Project"
)

echo ===================================================
echo             Starting EcoGenAI Server
echo ===================================================
echo.

if not exist "venv_win\Scripts\python.exe" (
    echo [ERROR] Virtual environment 'venv_win' not found in %CD%.
    pause
    exit /b 1
)

echo Starting Django server at http://127.0.0.1:8000/ ...
echo Opening default web browser in 2 seconds...
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:8000/"

venv_win\Scripts\python.exe manage.py runserver 127.0.0.1:8000
pause
