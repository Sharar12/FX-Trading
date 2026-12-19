#Requires -Version 5.1
<#
.SYNOPSIS
    End-to-end experiment runner: download data (if needed), train every model
    config from scratch on the GPU, then build the comparison table.
.EXAMPLE
    .\scripts\run_experiments.ps1                              # Dukascopy 1h, all models
    .\scripts\run_experiments.ps1 -SkipDownload -Overwrite
    .\scripts\run_experiments.ps1 -Source yahoo -Interval 1h -Models logit,transformer
#>
param(
    [ValidateSet("dukascopy", "yahoo")]
    [string]$Source = "dukascopy",
    [string[]]$Models = @("logit", "mlp", "lstm", "tcn", "transformer"),
    [string]$Interval = "1h",
    [string]$From = "",
    [switch]$SkipDownload,
    [switch]$Overwrite
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
. (Join-Path $Root "activate.ps1")

if (-not $SkipDownload) {
    if ($Source -eq "dukascopy") {
        $dlArgs = @((Join-Path $Root "scripts\download_dukascopy.py"), "--interval", $Interval)
        if ($From -ne "") { $dlArgs += @("--from", $From) }
        python @dlArgs
    } else {
        python (Join-Path $Root "scripts\download_data.py") --interval $Interval
    }
    if ($LASTEXITCODE -ne 0) { throw "data download failed" }
}

$suffix = if ($Source -eq "dukascopy") { "${Interval}_dukascopy" } else { $Interval }

foreach ($m in $Models) {
    $cfg = Join-Path $Root "configs\${m}_${suffix}.yaml"
    if (-not (Test-Path -LiteralPath $cfg)) { throw "config not found: $cfg" }
    $runName = "${m}_${suffix}"
    $trainArgs = @((Join-Path $Root "scripts\train.py"), "--config", $cfg, "--run-name", $runName)
    if ($Overwrite) { $trainArgs += "--overwrite" }
    Write-Host "`n################  $runName  ################" -ForegroundColor Cyan
    python @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "training failed for $runName (exit $LASTEXITCODE)" }
}

python (Join-Path $Root "scripts\compare_runs.py")
