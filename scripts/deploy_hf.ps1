param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceRepo
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Stage = Join-Path $env:TEMP "verilens-hf-space-deploy"

if (Test-Path $Stage) {
    Remove-Item -Recurse -Force $Stage
}

Write-Host "Cloning Hugging Face Space: $SpaceRepo ..." -ForegroundColor Cyan
git clone $SpaceRepo $Stage

Write-Host "Copying VeriLens AI production files..." -ForegroundColor Cyan
Copy-Item (Join-Path $Root "Dockerfile") $Stage -Force
Copy-Item (Join-Path $Root ".dockerignore") $Stage -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $Root "deploy\huggingface\README.md") (Join-Path $Stage "README.md") -Force
robocopy (Join-Path $Root "backend") (Join-Path $Stage "backend") /MIR /XD __pycache__ .pytest_cache /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null
robocopy (Join-Path $Root "frontend") (Join-Path $Stage "frontend") /MIR /XD node_modules dist .vite /NFL /NDL /NJH /NJS | Out-Null
robocopy (Join-Path $Root "src") (Join-Path $Stage "src") /MIR /XD __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null

Set-Location $Stage
git add .
git status --short
git commit -m "Deploy VeriLens AI v2.0"
git push

Write-Host "Pushed! Monitor the build log on your Hugging Face Space page." -ForegroundColor Green
