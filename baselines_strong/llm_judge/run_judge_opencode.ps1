#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Model    = 'nvidia/moonshotai/kimi-k3.1-pro',
    [string]$Fallback = 'nvidia/z-ai/glm-5.3-flash',
    [int]$Parallel    = 2
)

$ErrorActionPreference = 'Stop'

$scriptDir = $PSScriptRoot
if ([string]::IsNullOrEmpty($scriptDir)) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}

if ([string]::IsNullOrWhiteSpace($Model)) { throw 'error: -Model must not be empty' }
if ([string]::IsNullOrWhiteSpace($Fallback)) { throw 'error: -Fallback must not be empty' }
if ($Parallel -lt 1) { throw 'error: -Parallel must be at least 1' }

$promptPath = Join-Path $scriptDir 'PROMPT.txt'
if (-not (Test-Path -LiteralPath $promptPath -PathType Leaf)) {
    throw "error: missing $promptPath"
}

$jobsDir = Join-Path $scriptDir 'jobs'
if (-not (Test-Path -LiteralPath $jobsDir -PathType Container)) {
    throw "error: missing jobs folder $jobsDir"
}

if ($null -eq (Get-Command -Name 'opencode' -ErrorAction SilentlyContinue)) {
    throw 'error: opencode CLI not found on PATH'
}

$promptText = (Get-Content -LiteralPath $promptPath -Raw -Encoding UTF8).TrimEnd([char[]]"`r`n")
if ([string]::IsNullOrWhiteSpace($promptText)) {
    throw "error: $promptPath is empty"
}

$outDir = Join-Path $scriptDir ('out_' + ($Model -replace '/', '_'))
if (-not (Test-Path -LiteralPath $outDir -PathType Container)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}

function Test-ExistingResult([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 -ErrorAction Stop
    } catch {
        return $false
    }
    if ([string]::IsNullOrWhiteSpace($raw)) { return $false }
    if (-not $raw.TrimStart().StartsWith('[')) { return $false }
    try {
        $null = $raw | ConvertFrom-Json -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

$worker = {
    param(
        [string]$Batch,
        [string]$JobDir,
        [string]$OutDir,
        [string]$PromptText,
        [string]$PrimaryModel,
        [string]$FallbackModel
    )

    $ErrorActionPreference = 'Continue'
    try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }

    function Write-Utf8File([string]$Path, [string]$Text) {
        if ($null -eq $Text) { $Text = '' }
        $encoding = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($Path, $Text, $encoding)
    }

    function Remove-AnsiCodes([string]$Text) {
        if ($null -eq $Text) { return '' }
        $esc = [regex]::Escape([string][char]27)
        $patterns = @(
            ($esc + '\[[0-9;?]*[ -/]*[@-~]'),
            ($esc + '\][^\x07]*(\x07|' + $esc + '\\)'),
            ($esc + '[@-Z\\-_]')
        )
        foreach ($pattern in $patterns) {
            $Text = [regex]::Replace($Text, $pattern, '')
        }
        $Text = $Text.Replace([string][char]8, '')
        $Text = $Text -replace "`r`n", "`n"
        $Text = $Text -replace "`r", "`n"
        return $Text
    }

    function ConvertTo-NativeArgument([string]$Value) {
        $builder = New-Object System.Text.StringBuilder
        $backslashes = 0
        foreach ($character in $Value.ToCharArray()) {
            if ($character -eq [char]'\') {
                $backslashes++
                continue
            }
            if ($character -eq [char]'"') {
                [void]$builder.Append('\' * (($backslashes * 2) + 1))
                [void]$builder.Append('"')
                $backslashes = 0
                continue
            }
            if ($backslashes -gt 0) {
                [void]$builder.Append('\' * $backslashes)
                $backslashes = 0
            }
            [void]$builder.Append($character)
        }
        if ($backslashes -gt 0) {
            [void]$builder.Append('\' * ($backslashes * 2))
        }
        return $builder.ToString()
    }

    function Get-BalancedArray([string]$Text, [int]$Start) {
        $depth = 0
        $inString = $false
        $escaped = $false
        for ($i = $Start; $i -lt $Text.Length; $i++) {
            $character = $Text[$i]
            if ($inString) {
                if ($escaped) {
                    $escaped = $false
                } elseif ($character -eq [char]'\') {
                    $escaped = $true
                } elseif ($character -eq [char]'"') {
                    $inString = $false
                }
                continue
            }
            if ($character -eq [char]'"') {
                $inString = $true
                continue
            }
            if ($character -eq [char]'[') {
                $depth++
                continue
            }
            if ($character -eq [char]']') {
                $depth--
                if ($depth -eq 0) {
                    return $Text.Substring($Start, $i - $Start + 1)
                }
                if ($depth -lt 0) { return $null }
            }
        }
        return $null
    }

    function Test-ScoreShape([string]$Json) {
        try {
            $parsed = $Json | ConvertFrom-Json -ErrorAction Stop
        } catch {
            return $null
        }
        if ($null -eq $parsed) { return $null }
        $rows = @($parsed)
        if ($rows.Count -eq 0) { return $null }
        foreach ($row in $rows) {
            if ($null -eq $row) { return $null }
            if ($row -is [string] -or $row -is [ValueType]) { return $null }
            if ($null -eq $row.PSObject.Properties['id']) { return $null }
            if ($null -eq $row.PSObject.Properties['score']) { return $null }
        }
        return [pscustomobject]@{ Rows = $rows }
    }

    function Get-LastScoreArray([string]$Text) {
        if ([string]::IsNullOrEmpty($Text)) { return $null }
        $starts = New-Object System.Collections.ArrayList
        $square = 0
        $curly = 0
        $inString = $false
        $escaped = $false
        for ($i = 0; $i -lt $Text.Length; $i++) {
            $character = $Text[$i]
            if ($inString) {
                if ($escaped) {
                    $escaped = $false
                } elseif ($character -eq [char]'\') {
                    $escaped = $true
                } elseif ($character -eq [char]'"') {
                    $inString = $false
                }
                continue
            }
            if ($character -eq [char]'"') {
                $inString = $true
                continue
            }
            if ($character -eq [char]'[') {
                if ($square -eq 0 -and $curly -eq 0) { [void]$starts.Add($i) }
                $square++
                continue
            }
            if ($character -eq [char]']') {
                if ($square -gt 0) { $square-- }
                continue
            }
            if ($character -eq [char]'{') {
                $curly++
                continue
            }
            if ($character -eq [char]'}') {
                if ($curly -gt 0) { $curly-- }
            }
        }
        for ($index = $starts.Count - 1; $index -ge 0; $index--) {
            $candidate = Get-BalancedArray $Text ([int]$starts[$index])
            if ($null -eq $candidate) { continue }
            $shape = Test-ScoreShape $candidate
            if ($null -ne $shape) { return $shape }
        }
        return $null
    }

    function Test-IntegerScore($Value) {
        if ($null -eq $Value) { return $false }
        if ($Value -is [bool] -or $Value -is [string]) { return $false }
        if (-not ($Value -is [ValueType])) { return $false }
        $number = [double]$Value
        if ($number -lt 0 -or $number -gt 100) { return $false }
        return ([math]::Floor($number) -eq $number)
    }

    function Test-BatchScores($Rows, [string[]]$ExpectedIds) {
        foreach ($row in $Rows) {
            if ($row.id -is [ValueType]) { return $false }
            if ([string]::IsNullOrWhiteSpace([string]$row.id)) { return $false }
            if (-not (Test-IntegerScore $row.score)) { return $false }
        }
        foreach ($expectedId in $ExpectedIds) {
            $count = 0
            foreach ($row in $Rows) {
                if ([string]$row.id -ceq $expectedId) { $count++ }
            }
            if ($count -ne 1) { return $false }
        }
        return $true
    }

    $jsonPath = Join-Path $OutDir ($Batch + '.json')
    $logPath = Join-Path $OutDir ($Batch + '.log')
    $itemsPath = Join-Path $JobDir 'items.json'

    $expectedIds = @()
    try {
        $rawItems = Get-Content -LiteralPath $itemsPath -Raw -Encoding UTF8 -ErrorAction Stop
        $items = @($rawItems | ConvertFrom-Json -ErrorAction Stop)
        $expectedIds = @($items | ForEach-Object { [string]$_.id })
    } catch {
        return [pscustomobject]@{ Batch = $Batch; Status = 'failed'; Detail = ('cannot read items.json: ' + $_.Exception.Message) }
    }
    if ($expectedIds.Count -eq 0) {
        return [pscustomobject]@{ Batch = $Batch; Status = 'failed'; Detail = 'items.json contains no ids' }
    }

    $promptArgument = ConvertTo-NativeArgument $PromptText
    $attempts = @(
        [pscustomobject]@{ Label = 'primary'; Model = $PrimaryModel },
        [pscustomobject]@{ Label = 'retry'; Model = $PrimaryModel },
        [pscustomobject]@{ Label = 'fallback'; Model = $FallbackModel }
    )

    $lastDetail = 'no attempt made'
    foreach ($attempt in $attempts) {
        $raw = ''
        try {
            Push-Location -LiteralPath $JobDir -ErrorAction Stop
            $raw = (@(& opencode run -m $attempt.Model $promptArgument 2>&1 | ForEach-Object { [string]$_ }) -join "`n")
        } catch {
            $raw = 'opencode invocation failed: ' + $_.Exception.Message
        } finally {
            Pop-Location -ErrorAction SilentlyContinue
        }

        $text = Remove-AnsiCodes $raw
        Write-Utf8File $logPath $text

        $shape = Get-LastScoreArray $text
        if ($null -eq $shape) {
            $lastDetail = $attempt.Label + ' (' + $attempt.Model + '): no JSON score array found'
            continue
        }
        if (-not (Test-BatchScores $shape.Rows $expectedIds)) {
            $lastDetail = $attempt.Label + ' (' + $attempt.Model + '): ids or scores failed validation'
            continue
        }

        $clean = New-Object System.Collections.ArrayList
        foreach ($row in $shape.Rows) {
            [void]$clean.Add([pscustomobject]@{ id = [string]$row.id; score = [int][double]$row.score })
        }
        $json = ConvertTo-Json -InputObject @($clean) -Depth 4 -Compress
        Write-Utf8File $jsonPath $json
        return [pscustomobject]@{ Batch = $Batch; Status = 'done'; Detail = ($attempt.Label + ' / ' + $attempt.Model) }
    }

    return [pscustomobject]@{ Batch = $Batch; Status = 'failed'; Detail = $lastDetail }
}

$jobDirs = @(Get-ChildItem -LiteralPath $jobsDir -Directory | Sort-Object -Property Name)

$pending = @()
$skipped = @()
foreach ($jobDir in $jobDirs) {
    $existingJson = Join-Path $outDir ($jobDir.Name + '.json')
    if (Test-ExistingResult $existingJson) {
        $skipped += $jobDir.Name
    } else {
        $pending += [pscustomobject]@{ Name = $jobDir.Name; Path = $jobDir.FullName }
    }
}

Write-Host ("model:    {0}" -f $Model)
Write-Host ("fallback: {0}" -f $Fallback)
Write-Host ("parallel: {0}" -f $Parallel)
Write-Host ("output:   {0}" -f $outDir)
Write-Host ("batches:  {0} pending, {1} skipped" -f $pending.Count, $skipped.Count)
Write-Host ''

$results = @()
$running = @()
$nextIndex = 0

while ($nextIndex -lt $pending.Count -or $running.Count -gt 0) {
    while ($nextIndex -lt $pending.Count -and $running.Count -lt $Parallel) {
        $item = $pending[$nextIndex]
        $nextIndex++
        Write-Host ("[start] {0}" -f $item.Name)
        $job = Start-Job -Name $item.Name -ScriptBlock $worker -ArgumentList @($item.Name, $item.Path, $outDir, $promptText, $Model, $Fallback)
        $running += $job
    }

    if ($running.Count -eq 0) { break }

    $finishedJobs = @(Wait-Job -Job $running -Any)
    foreach ($job in $finishedJobs) {
        $result = $null
        $received = @()
        try {
            $received = @(Receive-Job -Job $job -ErrorAction SilentlyContinue)
        } catch {
            $received = @()
        }
        foreach ($entry in $received) {
            if ($null -ne $entry -and $null -ne $entry.PSObject.Properties['Batch'] -and $null -ne $entry.PSObject.Properties['Status']) {
                $result = $entry
            }
        }
        if ($null -eq $result) {
            $detail = 'job produced no result'
            if ($job.State -eq 'Failed') {
                $reason = $job.ChildJobs[0].JobStateInfo.Reason
                if ($null -ne $reason) { $detail = 'job failed: ' + $reason.Message }
            }
            $result = [pscustomobject]@{ Batch = $job.Name; Status = 'failed'; Detail = $detail }
        }

        Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
        $running = @($running | Where-Object { $_.Id -ne $job.Id })

        $results += $result
        if ($result.Status -eq 'done') {
            Write-Host ("[ done ] {0}  {1}" -f $result.Batch, $result.Detail)
        } else {
            Write-Host ("[ fail ] {0}  {1}" -f $result.Batch, $result.Detail)
        }
    }
}

$doneCount = @($results | Where-Object { $_.Status -eq 'done' }).Count
$failedResults = @($results | Where-Object { $_.Status -eq 'failed' })
$skippedCount = @($skipped).Count

Write-Host ''
if ($failedResults.Count -gt 0) {
    Write-Host 'failed batches:'
    foreach ($failure in $failedResults) {
        Write-Host ("  {0}  {1}" -f $failure.Batch, $failure.Detail)
    }
}
Write-Host ("done: {0}  skipped: {1}  failed: {2}" -f $doneCount, $skippedCount, $failedResults.Count)
Write-Host 'ALL DONE'
