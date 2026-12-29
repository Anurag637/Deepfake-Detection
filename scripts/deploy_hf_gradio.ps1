param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceRepo,
    [string]$GitName = "Anurag Pandey",
    [string]$GitEmail = "shiva-1pandey@users.noreply.huggingface.co"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Stage = Join-Path $env:TEMP "verilens-hf-gradio-deploy"

if (Test-Path $Stage) {
    Remove-Item -Recurse -Force $Stage
}

Write-Host "Cloning free Gradio Hugging Face Space: $SpaceRepo ..." -ForegroundColor Cyan
git clone $SpaceRepo $Stage
if ($LASTEXITCODE -ne 0) { throw "git clone failed ($LASTEXITCODE)." }

Write-Host "Copying VeriLens AI Gradio app + backend services..." -ForegroundColor Cyan
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\app.py") $Stage -Force
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\requirements.txt") $Stage -Force
Copy-Item (Join-Path $Root "deploy\huggingface_gradio\README.md") (Join-Path $Stage "README.md") -Force
$SampleDir = Join-Path $Root "deploy\huggingface_gradio\sample"
if (Test-Path $SampleDir) {
    robocopy $SampleDir (Join-Path $Stage "sample") /MIR /NFL /NDL /NJH /NJS | Out-Null
}
robocopy (Join-Path $Root "backend") (Join-Path $Stage "backend") /MIR /XD __pycache__ .pytest_cache tests /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null

Set-Location $Stage
git add .
git status --short
$changes = git diff --cached --name-only
if (-not $changes) {
    Write-Host "Already up to date - nothing new to commit or push." -ForegroundColor Green
    exit 0
}
git -c user.name="$GitName" -c user.email="$GitEmail" commit -m "Deploy VeriLens AI v2.0 (Free Gradio SDK)"
if ($LASTEXITCODE -ne 0) { throw "git commit failed ($LASTEXITCODE)." }

Write-Host "Pushing to Hugging Face (when prompted, use Username=HF username, Password=hf_... Write Token)..." -ForegroundColor Yellow
git push
if ($LASTEXITCODE -ne 0) { throw "git push failed ($LASTEXITCODE). Check your HF Write Access Token." }

Write-Host "Pushed! Open your Space page to watch the live build." -ForegroundColor Green
