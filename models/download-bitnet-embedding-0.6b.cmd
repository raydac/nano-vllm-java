@echo off
REM Download the BitNet 0.6B embedding GGUF into models\.
setlocal
where powershell.exe >nul 2>&1
if errorlevel 1 (
  echo powershell.exe not found on PATH.
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0download-bitnet-embedding-0.6b.ps1"
exit /b %ERRORLEVEL%
