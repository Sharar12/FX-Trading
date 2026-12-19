# Dot-source this file to activate the project environment:
#   . .\activate.ps1
# Every interpreter, cache, temp dir and artifact stays on this drive (project root).
# Nothing is written to C: by this project (external tools such as uv.exe/git.exe live on C:,
# but all of their caches are redirected below).

$FX_ROOT = $PSScriptRoot

# --- caches / state redirected into the project folder -------------------------
$env:UV_CACHE_DIR            = Join-Path $FX_ROOT ".cache\uv"
$env:UV_PYTHON_INSTALL_DIR   = Join-Path $FX_ROOT ".python"
$env:UV_PYTHON_BIN_DIR       = Join-Path $FX_ROOT ".python\bin"
$env:UV_TOOL_DIR             = Join-Path $FX_ROOT ".cache\uv-tools"
$env:UV_TOOL_BIN_DIR         = Join-Path $FX_ROOT ".python\bin"
$env:PIP_CACHE_DIR           = Join-Path $FX_ROOT ".cache\pip"
$env:XDG_CACHE_HOME          = Join-Path $FX_ROOT ".cache\xdg"
$env:XDG_CONFIG_HOME         = Join-Path $FX_ROOT ".cache\xdg-config"
$env:XDG_DATA_HOME           = Join-Path $FX_ROOT ".cache\xdg-data"
$env:TORCH_HOME              = Join-Path $FX_ROOT ".cache\torch"
$env:TORCH_EXTENSIONS_DIR    = Join-Path $FX_ROOT ".cache\torch-extensions"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $FX_ROOT ".cache\torchinductor"
$env:TRITON_CACHE_DIR        = Join-Path $FX_ROOT ".cache\triton"
$env:HF_HOME                 = Join-Path $FX_ROOT ".cache\huggingface"
$env:MPLCONFIGDIR            = Join-Path $FX_ROOT ".cache\matplotlib"
$env:NUMBA_CACHE_DIR         = Join-Path $FX_ROOT ".cache\numba"
$env:JOBLIB_TEMP_FOLDER      = Join-Path $FX_ROOT ".cache\joblib"
$env:JUPYTER_CONFIG_DIR      = Join-Path $FX_ROOT ".cache\jupyter\config"
$env:JUPYTER_DATA_DIR        = Join-Path $FX_ROOT ".cache\jupyter\data"
$env:JUPYTER_RUNTIME_DIR     = Join-Path $FX_ROOT ".cache\jupyter\runtime"
$env:IPYTHONDIR              = Join-Path $FX_ROOT ".cache\ipython"
$env:PYTHONPYCACHEPREFIX     = Join-Path $FX_ROOT ".cache\pycache"
$env:TMP                     = Join-Path $FX_ROOT ".cache\tmp"
$env:TEMP                    = Join-Path $FX_ROOT ".cache\tmp"

# CUDA: single visible GPU, deterministic-friendly settings, no CPU fallback.
$env:CUDA_VISIBLE_DEVICES    = "0"
$env:CUDA_DEVICE_ORDER       = "PCI_BUS_ID"

# Project-local data / artifacts
$env:FX_DATA_DIR      = Join-Path $FX_ROOT "data"
$env:FX_ARTIFACT_DIR  = Join-Path $FX_ROOT "artifacts"
$env:FX_CACHE_DIR     = Join-Path $FX_ROOT ".cache"
$env:PYTHONPATH       = Join-Path $FX_ROOT "src"
$env:PYTHONIOENCODING = "utf-8"

foreach ($d in @(
    $env:UV_CACHE_DIR, $env:UV_TOOL_DIR, $env:UV_PYTHON_INSTALL_DIR, $env:UV_PYTHON_BIN_DIR,
    $env:PIP_CACHE_DIR, $env:XDG_CACHE_HOME, $env:TORCH_HOME, $env:TORCH_EXTENSIONS_DIR,
    $env:TORCHINDUCTOR_CACHE_DIR, $env:TRITON_CACHE_DIR, $env:HF_HOME, $env:MPLCONFIGDIR,
    $env:NUMBA_CACHE_DIR, $env:JOBLIB_TEMP_FOLDER, $env:JUPYTER_CONFIG_DIR, $env:JUPYTER_DATA_DIR,
    $env:JUPYTER_RUNTIME_DIR, $env:IPYTHONDIR, $env:PYTHONPYCACHEPREFIX, $env:TMP,
    $env:FX_DATA_DIR, $env:FX_ARTIFACT_DIR
)) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
}

# --- activate the project virtual environment ---------------------------------
$activate = Join-Path $FX_ROOT ".venv\Scripts\Activate.ps1"
if (Test-Path -LiteralPath $activate) {
    . $activate
} else {
    Write-Host "[activate] .venv not found yet - run .\setup_env.ps1 first." -ForegroundColor Yellow
}
