# Waits for the running master.py to exit, then relaunches it so the newly appended steps run.
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root "runs\master.pid"
$old = [int](Get-Content $pidFile)
while (Get-Process -Id $old -ErrorAction SilentlyContinue) { Start-Sleep 60 }
$p = Start-Process -FilePath "C:\ProgramData\Anaconda3\envs\mamba_final\python.exe" -ArgumentList "master.py" `
    -WorkingDirectory (Join-Path $root "src") -WindowStyle Hidden -PassThru `
    -RedirectStandardError (Join-Path $root "runs\master2.stderr.txt")
$p.Id | Out-File -Encoding ascii $pidFile
