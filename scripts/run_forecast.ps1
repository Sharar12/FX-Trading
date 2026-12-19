#Requires -Version 5.1
<#
.SYNOPSIS
    Train next-100-candle forecasters for any subset of intervals and models, then
    rebuild artifacts\forecast_summary.md.
.EXAMPLE
    .\scripts\run_forecast.ps1 -Intervals 1h 4h 1d -Models transformer -Overwrite
    .\scripts\run_forecast.ps1 -Models logit,mlp,lstm,tcn,transformer
#>
param(
    [string[]]$Intervals = @("5s", "10s", "30s", "1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"),
    [string[]]$Models = @("logit", "mlp", "lstm", "tcn", "transformer"),
    [int]$Epochs = 0,
    [string]$TargetPair = "",
    [switch]$SkipBuild,
    [switch]$Overwrite
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
. (Join-Path $Root "activate.ps1")

if (-not $SkipBuild) {
    foreach ($iv in $Intervals) {
        if ($iv -notin @("5s", "10s", "30s", "1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d")) {
            throw "unsupported interval: $iv"
        }
    }
    Write-Host "`n=== Building derived intervals from base streams (1s / 1m / 1h) ===" -ForegroundColor Cyan
    # Deterministic OHLCV resampling of the base parquet files; always refreshed.
    python (Join-Path $Root "scripts\build_bars.py") --force
    if ($LASTEXITCODE -ne 0) { throw "build_bars failed (exit $LASTEXITCODE)" }
}

foreach ($iv in $Intervals) {
    foreach ($m in $Models) {
        $cfg = Join-Path $Root "configs\forecast_${m}.yaml"
        if (-not (Test-Path -LiteralPath $cfg)) { throw "config not found: $cfg" }
        $runName = "forecast_${m}_${iv}"
        $trainArgs = @((Join-Path $Root "scripts\train_forecast.py"), "--config", $cfg,
                       "--set", "data.interval=$iv", "--run-name", $runName)
        if ($TargetPair -ne "") { $trainArgs += @("--set", "data.target_pair=$TargetPair") }
        if ($Epochs -gt 0) { $trainArgs += @("--epochs", $Epochs) }
        if ($Overwrite) { $trainArgs += "--overwrite" }
        Write-Host "`n################  $runName  ################" -ForegroundColor Cyan
        python @trainArgs
        if ($LASTEXITCODE -ne 0) { throw "training failed for $runName (exit $LASTEXITCODE)" }
    }
}

python (Join-Path $Root "scripts\compare_forecasts.py")
