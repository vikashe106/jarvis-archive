# Register JARVIS's monitoring loop with Windows Task Scheduler.
#
# Run once, from an ordinary PowerShell prompt in the repo root:
#
#     powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_task.ps1
#
# To see what it would do without changing anything, add -WhatIf. To remove it
# later:  Unregister-ScheduledTask -TaskName 'JARVIS monitor' -Confirm:$false
#
# ---------------------------------------------------------------------------
# What this process can and cannot do
#
# It CANNOT trade. `run_scheduler.py` holds no ExecutionEngine, its Robinhood
# client is constructed with allow_writes=False so a write tool raises before it
# reaches the network, and three tests in tests/safety assert the absence of any
# order path. It reconciles, watches circuit breakers, collects news, checks for
# unprotected positions before the close, refreshes bars after it, and records
# what the decision pipeline would have done.
#
# Every five minutes, all day, including weekends. That is deliberate rather
# than wasteful: each job decides for itself whether it is due, market-hours
# jobs skip when the market is shut, and the close-relative jobs need the
# process to be alive during a twenty-minute window they cannot predict from a
# fixed clock time -- the market closes at 13:00 ET on half-days.
#
# ---------------------------------------------------------------------------
# Why the five-minute repeat is safe
#
# `--once` runs a single pass and exits, and the scheduler saves its per-job
# timing to data/live/scheduler_state.json and reloads it next time. Without
# that persistence every invocation would see every job as never-run: the
# overnight bar refresh would fire every five minutes all night and the event
# collector would spend several times its API budget. The state file is what
# makes "run one pass and exit" behave like a scheduler rather than a loop with
# amnesia.
#
# The one job where a missed run is permanently unrecoverable is event
# collection: no provider will sell us their 2026 news feed in 2030. That is the
# reason this is worth registering at all rather than running by hand.

[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string] $TaskName = 'JARVIS monitor',
    [int]    $EveryMinutes = 5
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
$script = Join-Path $repo 'scripts\run_scheduler.py'

foreach ($path in @($python, $script)) {
    if (-not (Test-Path $path)) {
        Write-Error "not found: $path`nRun this from the JARVIS repository root."
        exit 1
    }
}

Write-Host "repo    $repo"
Write-Host "python  $python"
Write-Host "task    $TaskName  (every $EveryMinutes minutes)"
Write-Host ''

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "A task named '$TaskName' already exists. Replacing it."
    if ($PSCmdlet.ShouldProcess($TaskName, 'Unregister existing task')) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    }
}

$action = New-ScheduledTaskAction `
    -Execute $python `
    -Argument "`"$script`" --once" `
    -WorkingDirectory $repo

# Repeat indefinitely from the next round five minutes. Starting at logon as
# well means the loop resumes after a reboot without anyone remembering to.
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes)

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2)

# IgnoreNew matters: the overnight bar refresh can run for a long time, and a
# second copy starting on top of it would have two processes writing the same
# parquet files.

if ($PSCmdlet.ShouldProcess($TaskName, 'Register scheduled task')) {
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description 'JARVIS monitoring loop. Read-only: cannot place orders.' `
        | Out-Null

    Write-Host ''
    Write-Host "Registered. It starts in about a minute."
    Write-Host ''
    Write-Host "  check it ran:   .\jarvis.cmd journal"
    Write-Host "  see the task:   Get-ScheduledTask -TaskName '$TaskName'"
    Write-Host "  run it now:     Start-ScheduledTask -TaskName '$TaskName'"
    Write-Host "  remove it:      Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"
    Write-Host ''
    Write-Host "Autonomy stays false and the capital limit stays `$0. This task"
    Write-Host "does not change either, and cannot: nothing in the process it"
    Write-Host "runs can place an order."
}
