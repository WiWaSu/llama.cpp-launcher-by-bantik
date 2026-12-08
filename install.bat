@echo off
setlocal

where winget >nul 2>&1 || (
    echo winget not found. Install "App Installer" from Microsoft Store and run this again.
    goto :end
)

where pwsh >nul 2>&1 && (
    echo PowerShell 7: already installed
) || (
    echo Installing PowerShell 7...
    winget install -e --id Microsoft.PowerShell --source winget || goto :fail
)

set "LLAMA="
where llama-server >nul 2>&1 && set "LLAMA=1"
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Packages\ggml.llamacpp_*" set "LLAMA=1"
if defined LLAMA (
    echo llama.cpp: already installed
) else (
    echo Installing llama.cpp...
    winget install -e --id ggml.llamacpp --source winget || goto :fail
)

echo.
echo Done. Open a new window and run llm.cmd
goto :end

:fail
echo.
echo Installation failed, see the winget output above.

:end
pause
