@echo off
chcp 65001 >nul
title Lev Shomea video agent
set PYTHONIOENCODING=utf-8
cd /d "%~dp0agent"
".venv\Scripts\python.exe" app.py
pause
