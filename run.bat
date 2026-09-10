@echo off
cd /d "%~dp0"
if not exist models mkdir models
python app.py
pause
