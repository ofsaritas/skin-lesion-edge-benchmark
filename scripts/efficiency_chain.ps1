# Efficiency measurements; run on an otherwise idle machine. Writes results/efficiency_stdout.txt
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = "C:\ProgramData\Anaconda3\envs\mamba_final\python.exe"
$log = Join-Path $root "results\efficiency_stdout.txt"
Set-Location (Join-Path $root "src")
foreach ($step in @("export.py --stage export", "export.py --stage int8eval", "benchmark.py", "export.py --stage latency")) {
    Add-Content $log "=== $(Get-Date -Format s) START $step"
    $args = $step.Split(" ")
    & $py @args *>> $log
    Add-Content $log "=== $(Get-Date -Format s) END $step rc=$LASTEXITCODE"
}
Add-Content $log "=== CHAIN DONE"
