param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceRepo
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Stage = Join-Path $env:TEMP "verilens-hf-gradio-deploy"

if (Test-Path $Stage) {
    Remove-Item -Recurse -Force $Stage
}

Write-Host "Cloning free Gradio Hugging Face Space: $SpaceRepo ..." -ForegroundColor Cyan
git clone $SpaceRepo $Stage

Write-Host "Copying VeriLens AI Gradio app + backend services..." -ForegroundColor Cyan
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\app.py") $Stage -Force
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\requirements.txt") $Stage -Force
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\README.md") (Join-Path $Stage "README.md") -Force
robocopy (Join-Path $Root "backend") (Join-Path $Stage "backend") /MIR /XD __pycache__ .pytest_cache tests /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null

Set-Location $Stage
git add .
git status --short
git commit -m "Deploy VeriLens AI v2.0 (Free Gradio SDK)"
git push

Write-Host "Pushed! Open your Space page to watch the live build." -ForegroundColor Green
