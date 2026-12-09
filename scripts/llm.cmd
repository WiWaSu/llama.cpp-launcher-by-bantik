@echo off
setlocal
set "BIN=%~dp0llm-launcher.exe"
if not exist "%BIN%" (
  echo llm-launcher.exe not found. Build with: cargo build --release -p llm-launcher
  exit /b 1
)
"%BIN%" %*
