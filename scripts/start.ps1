param(
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PyCandidates = @(
    (Join-Path $Root ".venv\Scripts\python.exe"),
    (Join-Path $env:LOCALAPPDATA "verilens-venv\Scripts\python.exe")
)
$Py = $PyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Py) {
    Write-Error "Python virtual environment not found. See README.md for setup."
}

if ($Dev) {
    Write-Host "Starting VeriLens AI Backend (8000) + Frontend Dev Server (5173)..." -ForegroundColor Cyan
    Start-Process -FilePath $Py -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload" -WorkingDirectory (Join-Path $Root "backend")
    Set-Location (Join-Path $Root "frontend")
    npm run dev
} else {
    $DistIndex = Join-Path $Root "frontend\dist\index.html"
    if (-not (Test-Path $DistIndex)) {
        Write-Host "Building production frontend bundle..." -ForegroundColor Yellow
        Push-Location (Join-Path $Root "frontend")
        npm install --no-audit --no-fund
        npm run build
        Pop-Location
    }
    Write-Host "Starting VeriLens AI SaaS Platform on http://127.0.0.1:8000 ..." -ForegroundColor Green
    Set-Location (Join-Path $Root "backend")
    & $Py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
}
