# start-jarvis.ps1 - keep a Claude Code Remote Control host named "jarvis" running.
# Restarts 30 seconds after any exit. Stop it by closing its window.
# Guardrails for every spawned session live in .claude\settings.json.
#
# --continue reattaches to the last session recorded here, but exits with an
# error when none was recorded in roughly the last 4 hours (e.g. after a reboot
# or overnight). When that happens quickly, start a fresh session instead, so
# the loop never spins on an error every 30 seconds.

$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\you\jarvis'

while ($true) {
    Set-Location $repo
    $started = Get-Date
    Write-Host "[$(Get-Date -Format s)] claude remote-control --continue (jarvis)"
    try {
        # --continue cannot be combined with --spawn (the CLI rejects it).
        & claude remote-control --name jarvis --continue
        $code = $LASTEXITCODE
    } catch {
        Write-Host "claude failed to start: $($_.Exception.Message)"
        $code = -1
    }
    $ran = ((Get-Date) - $started).TotalSeconds
    if ($code -ne 0 -and $ran -lt 20) {
        Write-Host "[$(Get-Date -Format s)] nothing to continue; starting a fresh jarvis session"
        try {
            & claude remote-control --name jarvis --spawn same-dir
            $code = $LASTEXITCODE
        } catch {
            Write-Host "claude failed to start: $($_.Exception.Message)"
        }
    }
    Write-Host "[$(Get-Date -Format s)] exited (code $code). Restarting in 30 seconds; close this window to stop."
    Start-Sleep -Seconds 30
}
