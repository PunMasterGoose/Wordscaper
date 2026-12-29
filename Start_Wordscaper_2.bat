@echo off
setlocal
cd /d "%~dp0"
echo Connect and unlock the iPhone. F12 starts or pauses. Esc exits.
echo Open diagnostics\wordscaper\live.html for the live dashboard.
py -m wordscaper.cli ios --standby --record-session --max-words 0 %*
if errorlevel 1 (
  echo Wordscaper stopped. Review the message above.
  pause
  exit /b 1
)
