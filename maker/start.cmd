@echo off
cd /d "%~dp0"
python -B -X utf8 maker.py
if errorlevel 1 pause
