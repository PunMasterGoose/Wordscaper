@echo off
setlocal
cd /d "%~dp0"
echo Connect and unlock the iPhone. Wait for the F12 listener message. Esc exits.
echo Answer list mode. For a hidden level use --level NUMBER.
echo Open diagnostics\wordscaper\live.html for the live dashboard.
py -m wordscaper.cli ios --standby --answer-list --record-session --max-words 0 %*
if errorlevel 1 (
  echo Wordscaper stopped. Review the message above.
  pause
  exit /b 1
)
