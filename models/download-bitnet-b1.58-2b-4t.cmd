@echo off
REM Download BitNet b1.58 2B chat into models\bitnet-b1.58-2B-4T.
setlocal
where powershell.exe >nul 2>&1
if errorlevel 1 (
  echo powershell.exe not found on PATH.
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0download-bitnet-b1.58-2b-4t.ps1"
exit /b %ERRORLEVEL%
