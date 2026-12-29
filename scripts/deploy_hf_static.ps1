param(
    [Parameter(Mandatory = $true)]
    [string]$StaticSpaceRepo,
    [string]$BackendSpaceUrl = "https://shiva-1pandey-verilens-ai.hf.space",
    [string]$GitName = "Anurag Pandey",
    [string]$GitEmail = "shiva-1pandey@users.noreply.huggingface.co"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BuildStage = Join-Path $env:LOCALAPPDATA "verilens-fe-build"
$DeployStage = Join-Path $env:TEMP "verilens-hf-static-deploy"

if (-not (Test-Path (Join-Path $BuildStage "node_modules"))) {
    New-Item -ItemType Directory -Force -Path $BuildStage | Out-Null
    Copy-Item (Join-Path $Root "frontend\package.json") $BuildStage -Force
    Copy-Item (Join-Path $Root "frontend\package-lock.json") $BuildStage -Force
    Set-Location $BuildStage
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed ($LASTEXITCODE)." }
}

Write-Host "Building full-screen React UI wired to $BackendSpaceUrl ..." -ForegroundColor Cyan
robocopy (Join-Path $Root "frontend\src") (Join-Path $BuildStage "src") /MIR /NFL /NDL /NJH /NJS | Out-Null
robocopy (Join-Path $Root "frontend\public") (Join-Path $BuildStage "public") /MIR /NFL /NDL /NJH /NJS | Out-Null
Copy-Item (Join-Path $Root "frontend\index.html") $BuildStage -Force
Copy-Item (Join-Path $Root "frontend\tsconfig.json") $BuildStage -Force
Copy-Item (Join-Path $Root "frontend\vite.config.ts") $BuildStage -Force

Set-Location $BuildStage
$env:VITE_HF_SPACE_URL = $BackendSpaceUrl
npm run typecheck
if ($LASTEXITCODE -ne 0) { throw "typecheck failed ($LASTEXITCODE)." }
npm run build
if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)." }
Remove-Item Env:VITE_HF_SPACE_URL -ErrorAction SilentlyContinue

if (Test-Path $DeployStage) { Remove-Item -Recurse -Force $DeployStage }
git clone $StaticSpaceRepo $DeployStage
if ($LASTEXITCODE -ne 0) { throw "git clone failed ($LASTEXITCODE)." }

# Copy built static HTML/JS/CSS ONLY (exclude sample PNG/JPG binaries so HF non-Xet git push succeeds)
robocopy (Join-Path $BuildStage "dist") $DeployStage /MIR /XD .git sample /NFL /NDL /NJH /NJS | Out-Null
Copy-Item (Join-Path $Root "deploy\hf_static\README.md") (Join-Path $DeployStage "README.md") -Force
# Adjust README for prebuilt dist uploaded straight to repo root
(Get-Content (Join-Path $DeployStage "README.md")) -replace "app_build_command:.*\r?\n", "" -replace "app_file: dist/index.html", "app_file: index.html" | Set-Content (Join-Path $DeployStage "README.md") -Encoding UTF8

Set-Location $DeployStage
git add -A
$changes = git diff --cached --name-only
if (-not $changes) {
    Write-Host "Already up to date - nothing new to push." -ForegroundColor Green
    exit 0
}
git -c user.name="$GitName" -c user.email="$GitEmail" commit -m "Deploy VeriLens AI custom React UI (Static Space)"
if ($LASTEXITCODE -ne 0) { throw "git commit failed ($LASTEXITCODE)." }
git push
if ($LASTEXITCODE -ne 0) { throw "git push failed ($LASTEXITCODE)." }
Write-Host "Deployed! Open your Static Space URL." -ForegroundColor Green
