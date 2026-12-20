@echo off
cd /d "%~dp0"
where pyw >nul 2>nul
if errorlevel 1 (
    py dashboard.py
    if errorlevel 1 pause
) else (
    start "" pyw "%~dp0dashboard.py"
)
