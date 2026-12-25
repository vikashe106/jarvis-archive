# Run locally on the Windows host. No task changes or requests to external services.
[CmdletBinding()]
param([string]$Repo = (Split-Path -Parent $PSScriptRoot))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if (-not (Test-Path -LiteralPath (Join-Path $Repo 'scripts\run_scheduler.py') -PathType Leaf)) {
    throw 'Pass -Repo with the path to the JARVIS checkout that owns the desktop data.'
}
$root = (Resolve-Path -LiteralPath $Repo).ProviderPath.TrimEnd('\')
function Convert-AuditTime($Value) {
    if (!$Value) { return $null }
    try { return ([datetimeoffset]$Value).UtcDateTime.ToString('o') }
    catch { return $null }
}
function Get-AuditFiles([string]$Relative, [string]$Filter) {
    $folder = Join-Path $root $Relative
    $r = [ordered]@{ area=$Relative; mask=$Filter; status='UNKNOWN'; count=$null; newestUtc=$null; bytes=$null }
    try {
        if (Test-Path -LiteralPath $folder -PathType Container) {
            $items = @(Get-ChildItem -LiteralPath $folder -File -Filter $Filter -Recurse -Force)
            $r.count = $items.Count
            $r.status = 'EMPTY'
            if ($items.Count) {
                $r.status = 'PRESENT'
                $r.newestUtc = Convert-AuditTime (($items | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc)
                $r.bytes = ($items | Measure-Object -Property Length -Sum).Sum
            }
        } else { $r.status = 'MISSING' }
    } catch { $r.status = 'UNREADABLE' }
    return $r
}
$result = [ordered]@{
    observedUtc = [datetime]::UtcNow.ToString('o')
    head = 'UNKNOWN'
    changedPaths = $null
    taskInventory = 'UNKNOWN'
    tasks = @()
    schedulerState = 'UNKNOWN'
    savedUtc = $null
    jobs = @()
    artifacts = @()
}
try {
    $hash = & git --no-optional-locks -C $root rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $hash -match '^[a-f0-9]{40}$') {
        $result.head = $hash
        $changes = @(& git --no-optional-locks -C $root status --porcelain 2>$null)
        if ($LASTEXITCODE -eq 0) { $result.changedPaths = $changes.Count }
    }
} catch {}
try {
    $tasks = @(Get-ScheduledTask | Where-Object { $_.TaskName -like 'JARVIS*' -or
        ($_.Actions.Arguments -match 'run_scheduler\.py|paper_(trade|live|review|snapshot)') })
    $result.taskInventory = 'READ'
    foreach ($task in $tasks) {
        $entry = [ordered]@{
            name = 'other matching task'
            state = [string]$task.State
            triggers = @($task.Triggers | ForEach-Object { $_.CimClass.CimClassName })
            repetition = @($task.Triggers | ForEach-Object { $_.Repetition.Interval })
            startWhenAvailable = $task.Settings.StartWhenAvailable
            wakeToRun = $task.Settings.WakeToRun
            multipleInstances = [string]$task.Settings.MultipleInstances
            timeLimit = $task.Settings.ExecutionTimeLimit
            actions = @()
            lastUtc = $null
            nextUtc = $null
            resultCode = $null
            missed = $null
        }
        if ($task.TaskName -match '^JARVIS[ A-Za-z_-]*$') { $entry.name = $task.TaskName }
        foreach ($action in $task.Actions) {
            $cmd = "$($action.Execute) $($action.Arguments)"
            $entry.actions += [ordered]@{
                scheduler = [bool]($cmd -match 'run_scheduler\.py')
                once = [bool]($cmd -match '--once\b')
                paperWrapper = [bool]($cmd -match 'paper_(trade|live|review|snapshot)')
                executeFlagVisible = [bool]($cmd -match '--execute\b')
                workingDirMatches = ($action.WorkingDirectory -eq $root)
                pointsAtRepo = ($cmd.IndexOf($root + '\', [StringComparison]::OrdinalIgnoreCase) -ge 0)
            }
        }
        try {
            $info = $task | Get-ScheduledTaskInfo
            $entry.lastUtc = Convert-AuditTime $info.LastRunTime
            $entry.nextUtc = Convert-AuditTime $info.NextRunTime
            $entry.resultCode = $info.LastTaskResult
            $entry.missed = $info.NumberOfMissedRuns
        } catch { $entry.state += ' / history UNKNOWN' }
        $result.tasks += $entry
    }
} catch { $result.taskInventory = 'UNKNOWN or partial' }
try {
    $statePath = Join-Path $root 'data\live\scheduler_state.json'
    $state = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -ne $state.jobs) {
        $result.savedUtc = Convert-AuditTime $state.saved_at
        foreach ($job in $state.jobs.PSObject.Properties) {
            if ($job.Name -notmatch '^[a-zA-Z_]+$') { continue }
            $j = $job.Value
            $result.jobs += [ordered]@{
                name = $job.Name
                lastRunUtc = Convert-AuditTime $j.last_run
                successUtc = Convert-AuditTime $j.last_success
                runs = [long]$j.total_runs
                failures = [long]$j.total_failures
                consecutiveFailures = [long]$j.consecutive_failures
                disabled = [bool]$j.disabled_reason
            }
        }
        $result.schedulerState = 'READ'
    }
} catch { $result.schedulerState = 'MISSING or unreadable' }
$result.artifacts = @(
    Get-AuditFiles 'data\reference\liquid_universe' '*.parquet'
    Get-AuditFiles 'data\historical\daily' '*.parquet'
    Get-AuditFiles 'data\events\event_archive' '*.parquet'
    Get-AuditFiles 'data\live' 'catalysts.jsonl'
    Get-AuditFiles 'data\options' '*.parquet'
    Get-AuditFiles 'data\shadow' '*.jsonl'
    Get-AuditFiles 'data\research' 'events.sqlite3'
    Get-AuditFiles 'data\research\eodhd' 'receipts.jsonl'
    Get-AuditFiles 'data\research\activity' '*.jsonl'
    Get-AuditFiles 'data\paper\logs' '*.log'
)
$result | ConvertTo-Json -Depth 8
