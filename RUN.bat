@echo off
REM Drone Monitoring AI - double-click to launch (Windows)
REM First run creates .venv and installs dependencies, then opens the dashboard.
cd /d %~dp0
python run.py
pause
