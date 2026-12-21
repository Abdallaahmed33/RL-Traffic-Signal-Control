@echo off
setlocal
set "RL_GUI_DIR=%~dp0"
set "RL_PROJECT_DIR=%~dp0..\Final Project Implementation\Project"
set "RL_GUI_PYTHON=%RL_PROJECT_DIR%\.venv\Scripts\python.exe"

if exist "%RL_GUI_PYTHON%" (
    "%RL_GUI_PYTHON%" "%RL_GUI_DIR%traffic_gui.py"
) else (
    py -3.14 "%RL_GUI_DIR%traffic_gui.py"
)

if errorlevel 1 pause
