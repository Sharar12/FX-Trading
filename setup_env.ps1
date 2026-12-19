#Requires -Version 5.1
<#
.SYNOPSIS
    One-shot bootstrap for the FX research environment.
.DESCRIPTION
    Creates a Python 3.12 interpreter and virtual environment inside the project folder,
    redirects every cache/temp directory into .\.cache, and installs a CUDA-only PyTorch
    stack plus research dependencies. Nothing is installed or cached on C:.
#>
$ErrorActionPreference = "Continue"   # native tools (uv) write progress to stderr; check $LASTEXITCODE instead
$Root = $PSScriptRoot

. (Join-Path $Root "activate.ps1")

$Venv    = Join-Path $Root ".venv"
$Python  = Join-Path $Venv "Scripts\python.exe"
$ReqFile = Join-Path $Root "requirements.txt"

Write-Host "`n=== FX research environment ===" -ForegroundColor Cyan
Write-Host "Project root     : $Root"
Write-Host "Python installs  : $env:UV_PYTHON_INSTALL_DIR"
Write-Host "Venv             : $Venv"
Write-Host "UV cache         : $env:UV_CACHE_DIR"
Write-Host "TMP/TEMP         : $env:TEMP"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required on PATH (used only as a bootstrap tool; all its state is redirected above)."
}

# 1. Managed Python 3.12 lives under .\.python (never touches C:)
if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host "`n[1/4] Creating Python 3.12 venv at $Venv ..." -ForegroundColor Cyan
    uv venv $Venv --python 3.12 --python-preference only-managed --seed
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed with exit code $LASTEXITCODE" }
} else {
    Write-Host "`n[1/4] Venv already exists at $Venv" -ForegroundColor Green
}

# 2. PyTorch built against CUDA 13.2 (Blackwell / RTX 50xx capable)
Write-Host "`n[2/4] Installing CUDA 13.2 PyTorch ..." -ForegroundColor Cyan
uv pip install --python $Python `
    --index-url https://download.pytorch.org/whl/cu132 `
    --index-strategy unsafe-best-match `
    "torch==2.16.0+cu132"
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed with exit code $LASTEXITCODE" }

# 3. Remaining research dependencies from PyPI
Write-Host "`n[3/4] Installing research dependencies ..." -ForegroundColor Cyan
uv pip install --python $Python -r $ReqFile
if ($LASTEXITCODE -ne 0) { throw "Dependency install failed with exit code $LASTEXITCODE" }

# 3b. Optional: dukascopy-node CLI for Dukascopy data (Node.js is expected on D:, e.g. D:\Apps\Node.js).
#     npm cache and package live inside the project.
if (Get-Command npm -ErrorAction SilentlyContinue) {
    Write-Host "`n[3b/5] Installing dukascopy-node into tools\dukascopy-node ..." -ForegroundColor Cyan
    npm install --prefix (Join-Path $Root "tools\dukascopy-node") dukascopy-node@1.52.0 `
        --no-audit --no-fund --cache (Join-Path $Root ".cache\npm") 2>&1 | Select-Object -Last 3
    if ($LASTEXITCODE -ne 0) { throw "dukascopy-node install failed with exit code $LASTEXITCODE" }
} else {
    Write-Host "`n[3b/5] npm not found - skipping dukascopy-node (Yahoo source still works)." -ForegroundColor Yellow
}

# 4. Verify GPU-only setup
Write-Host "`n[4/5] Verifying CUDA ..." -ForegroundColor Cyan
& $Python (Join-Path $Root "scripts\verify_env.py")
if ($LASTEXITCODE -ne 0) { throw "Environment verification failed." }

Write-Host "`nDone. Activate in any new shell with:  . .\activate.ps1" -ForegroundColor Green
