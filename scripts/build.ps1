$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo build --workspace --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$out = 'dist\LLM-Launcher'
Remove-Item -Recurse -Force dist -ErrorAction SilentlyContinue
New-Item -ItemType Directory $out | Out-Null
Copy-Item target\release\llm-gui.exe, target\release\llm-launcher.exe, target\release\llm-cli.exe $out
Copy-Item -Recurse templates $out
Compress-Archive "$out\*" dist\LLM-Launcher-windows-x64.zip
Write-Host "dist\LLM-Launcher-windows-x64.zip"
