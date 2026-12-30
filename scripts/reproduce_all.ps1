<#
.SYNOPSIS
    One-command deterministic reproducibility script for WaitLift-4D (Windows PowerShell 5.1).

.DESCRIPTION
    Runs EDA, 2D detection caching, controlled W0-W5 ablation suite (Table 1),
    VLM provider subset comparison (Table 2), and all 3 signature figures + failure gallery.
    Zero paid API keys required by default (DeterministicFallbackProvider).

.PARAMETER Mode
    'synthetic' (default, offline smoke benchmark) or 'tj4d' (full local TJ4DRadSet run).

.PARAMETER DatasetRoot
    Path to local TJ4DRadSet directory (required when -Mode tj4d).

.PARAMETER PythonExe
    Path to Python interpreter (default: D:\anaconda\envs\yolo\python.exe).

.PARAMETER OutputRoot
    Root output directory for tables, KITTI predictions, and figures.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1 -Mode synthetic

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1 -Mode tj4d -DatasetRoot "D:\Dataset\TJ4DRadSet"
#>

param(
    [ValidateSet("synthetic", "tj4d")]
    [string]$Mode = "synthetic",

    [string]$DatasetRoot = "",

    [string]$PythonExe = "D:\anaconda\envs\yolo\python.exe",

    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path $PythonExe)) {
    Write-Warning "Configured Python not found at $PythonExe; falling back to 'python' on PATH."
    $PythonExe = "python"
}

if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $RepoRoot ("outputs\" + $Mode)
}

if ($Mode -eq "tj4d" -and [string]::IsNullOrWhiteSpace($DatasetRoot)) {
    throw "When -Mode tj4d is selected, -DatasetRoot <path_to_TJ4DRadSet> must be provided."
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:MPLBACKEND = "Agg"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " WaitLift-4D One-Command Reproducibility Pipeline" -ForegroundColor Cyan
Write-Host " Mode       : $Mode" -ForegroundColor Cyan
Write-Host " Python     : $PythonExe" -ForegroundColor Cyan
Write-Host " OutputRoot : $OutputRoot" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$DataArgs = @()
if ($Mode -eq "synthetic") {
    $DataArgs = @("--synthetic")
} else {
    $DataArgs = @("--dataset-root", $DatasetRoot)
}

$EdaDir = Join-Path $OutputRoot "eda"
$CachePath = Join-Path $OutputRoot "cache\detections_2d.json"
$AblationDir = Join-Path $OutputRoot "ablations"
$VlmDir = Join-Path $OutputRoot "vlm_subset"
$FigDir = Join-Path $OutputRoot "figures"

Write-Host "`n[Step 1/5] Dataset Verification & Sparsity EDA..." -ForegroundColor Yellow
& $PythonExe -m waitlift4d.cli eda @DataArgs --split test --output-dir $EdaDir
if ($LASTEXITCODE -ne 0) { throw "EDA step failed with exit code $LASTEXITCODE" }

Write-Host "`n[Step 2/5] Generating / Loading Offline 2D Detection Cache..." -ForegroundColor Yellow
& $PythonExe -m waitlift4d.cli cache @DataArgs --split test --output $CachePath
if ($LASTEXITCODE -ne 0) { throw "Cache step failed with exit code $LASTEXITCODE" }

Write-Host "`n[Step 3/5] Running Controlled W0-W5 Ablation Suite (Table 1)..." -ForegroundColor Yellow
& $PythonExe -m waitlift4d.cli ablate @DataArgs --split test --det-cache $CachePath --output-dir $AblationDir --export-kitti-mode W5
if ($LASTEXITCODE -ne 0) { throw "Ablation step failed with exit code $LASTEXITCODE" }

Write-Host "`n[Step 4/5] Running VLM Provider Subset Comparison (Table 2)..." -ForegroundColor Yellow
& $PythonExe -m waitlift4d.cli vlm-subset @DataArgs --split test --det-cache $CachePath --output-dir $VlmDir
if ($LASTEXITCODE -ne 0) { throw "VLM subset step failed with exit code $LASTEXITCODE" }

Write-Host "`n[Step 5/5] Rendering 3 Signature Figures & Failure Gallery..." -ForegroundColor Yellow
& $PythonExe -m waitlift4d.cli viz @DataArgs --split test --det-cache $CachePath --output-dir $FigDir
if ($LASTEXITCODE -ne 0) { throw "Visualization step failed with exit code $LASTEXITCODE" }

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host " WaitLift-4D Reproduction Complete ($Mode)!" -ForegroundColor Green
Write-Host " Table 1 : $(Join-Path $AblationDir 'table1_ablation.md')" -ForegroundColor Green
Write-Host " Table 2 : $(Join-Path $VlmDir 'table2_vlm_subset.md')" -ForegroundColor Green
Write-Host " Figures : $FigDir" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
