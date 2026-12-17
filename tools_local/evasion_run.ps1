# A20 adaptive evasion driver: calls the attacker (opencode, meta/muse-ember-1.1) and the judges
# (cmdc, z-ai/glm-5.3-flash and deepseek/deepseek-v4.1-flash), and runs fusion.evasion in WSL.
# Each LLM call runs in its own folder holding only its prompt file, with no other tools.
# Resumable: finished steps leave a .done marker. Logs to runs/evasion/driver.log.
param([string[]] $Targets = @('fusion', 'deberta'), [int] $Rounds = 10, [int] $Parallel = 4,
      [switch] $JudgeOnly, [switch] $SkipJudging)
$ErrorActionPreference = 'Continue'  # native stderr (warnings) must not abort; failures are checked via exit codes
$Root = 'F:\Chatgphis training'
Set-Location $Root
$EV = Join-Path $Root 'runs\evasion'
$Log = Join-Path $EV 'driver.log'
$Stage = Join-Path $EV '_stage'
$WriterModel = 'meta/muse-ember-1.1'
$Judges = [ordered]@{ glm = 'z-ai/glm-5.3-flash'; deepseek = 'deepseek/deepseek-v4.1-flash' }
$WriterConfig = Join-Path $EV 'opencode_writer.json'
if (-not (Test-Path $WriterConfig)) {
  '{"$schema":"https://opencode.ai/config.json","share":"disabled","permission":{"read":"allow","grep":"deny","glob":"deny","list":"deny","edit":"deny","bash":"deny","external_directory":"deny","webfetch":"deny","websearch":"deny","task":"deny"}}' |
    Set-Content -Encoding ascii $WriterConfig
}

function Write-Log([string] $msg) { $line = "[$(Get-Date -Format 'HH:mm:ss')] $msg"; Add-Content -Path $Log -Value $line; Write-Output $line }
function Invoke-Py([string] $pyArgs, [string] $venv = 'venv') {
  $cmd = "cd '/mnt/f/Chatgphis training' && ~/$venv/bin/python $pyArgs 2>&1"
  $out = & wsl -e bash -c $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'Warning|warn\(|Loading weights' }
  $code = $LASTEXITCODE
  $out | Select-Object -Last 6 | ForEach-Object { Write-Log "  $_" }
  if ($code -ne 0) { throw "python failed ($code): $pyArgs" }
  return $out
}
function Queue-Log([string] $msg) { Add-Content -Path (Join-Path $Root 'runs\gpu_queue.log') -Value "[$(Get-Date -Format 'HH:mm')] $msg" }

# Run LLM calls for a list of @{prompt=<file>; out=<file>; kind='writer'|'glm'|'deepseek'} in parallel, with retries.
function Invoke-Calls($calls, [string] $okPattern) {
  foreach ($attempt in 1..3) {
    $todo = @($calls | Where-Object { -not ((Test-Path $_.out) -and ((Get-Content -Raw $_.out) -match $okPattern)) })
    if ($todo.Count -eq 0) { return }
    if ($attempt -gt 1) { Write-Log "  retry $($todo.Count) call(s), attempt $attempt" }
    $jobs = @()
    foreach ($c in $todo) {
      while (@($jobs | Where-Object { $_.State -eq 'Running' }).Count -ge $Parallel) { Start-Sleep -Seconds 2 }
      $dir = Join-Path $Stage ([IO.Path]::GetFileNameWithoutExtension($c.out) + '_' + [guid]::NewGuid().ToString('N').Substring(0, 6))
      New-Item -ItemType Directory -Force $dir | Out-Null
      Copy-Item $c.prompt (Join-Path $dir 'prompt.txt')
      $jobs += Start-Job -ArgumentList $c.kind, $dir, $c.out, $WriterModel, $Judges[$c.kind], $WriterConfig -ScriptBlock {
        param($kind, $dir, $out, $writerModel, $judgeModel, $writerConfig)
        Set-Location $dir
        if ($kind -eq 'writer') {
          $env:OPENCODE_CONFIG = $writerConfig
          $p = 'Read the file prompt.txt in this folder and do the task it describes. Do not read any other file and do not use any other tool. Reply only with the JSON lines it asks for.'
          $raw = opencode run --standalone --archived -m $writerModel $p 2>&1 | ForEach-Object { "$_" }
        } else {
          $p = 'Read the file prompt.txt in this folder and do the task it describes. Do not read any other file. Do not run commands. Reply only with the JSON lines it asks for.'
          $raw = cmdc -p $p -m $judgeModel --skip-onboarding --no-session -t --max-turns 6 2>&1 | ForEach-Object { "$_" }
        }
        [IO.File]::WriteAllText($out, ($raw -join "`n"), (New-Object Text.UTF8Encoding $false))
      }
    }
    $jobs | Wait-Job | Out-Null
    $jobs | Remove-Job -Force
  }
  $bad = @($calls | Where-Object { -not ((Test-Path $_.out) -and ((Get-Content -Raw $_.out) -match $okPattern)) })
  if ($bad.Count -gt 0) { throw "no usable reply after 3 attempts: $($bad.out -join ', ')" }
}

function Score-Set([string] $setRel, [string] $outDirRel, [string[]] $which) {
  if ($which -contains 'fv') { Invoke-Py "-m fusion.evasion score --set $setRel/candidates.parquet --out $outDirRel/scores_fv.csv" | Out-Null }
  if ($which -contains 'deberta') {
    $cmd = "cd '/mnt/f/Chatgphis training/baselines_strong' && ~/venv26/bin/python score_saved.py --model-dir ../runs/deberta_v3_base_seed13_model --input ../$setRel/candidates.parquet --out ../$outDirRel/scores_deberta.csv 2>&1"
    & wsl -e bash -c $cmd 2>&1 | Select-Object -Last 1 | ForEach-Object { Write-Log "  $_" }
    if ($LASTEXITCODE -ne 0) { throw "DeBERTa scoring failed for $setRel" }
  }
}

New-Item -ItemType Directory -Force $Stage | Out-Null
Queue-Log "start evasion A20 driver (targets $($Targets -join ','))"
try {
  foreach ($T in $Targets) {
    if (-not $JudgeOnly) {
      foreach ($r in 1..$Rounds) {
        $rr = '{0:D2}' -f $r
        $rdirRel = "runs/evasion/$T/round_$rr"
        $rdir = Join-Path $Root ($rdirRel -replace '/', '\')
        if (Test-Path (Join-Path $rdir 'merged.done')) { continue }
        Write-Log "target $T round $r"
        if (-not (Test-Path (Join-Path $rdir 'batch_01.txt'))) { Invoke-Py "-m fusion.evasion prompts --target $T --round $r" | Out-Null }
        $calls = Get-ChildItem $rdir -Filter 'batch_*.txt' | Sort-Object Name | ForEach-Object {
          @{ prompt = $_.FullName; out = ($_.FullName -replace '\.txt$', '.out'); kind = 'writer' } }
        Invoke-Calls $calls '"rewrite"'
        if (-not (Test-Path (Join-Path $rdir 'collected.done'))) {
          Invoke-Py "-m fusion.evasion collect --target $T --round $r" | Out-Null
          New-Item (Join-Path $rdir 'collected.done') -ItemType File | Out-Null
        }
        $which = if ($T -eq 'fusion') { @('fv') } else { @('deberta') }
        $cands = Join-Path $rdir 'candidates.parquet'
        if ((Test-Path $cands) -and ((Get-Item $cands).Length -gt 0)) { Score-Set $rdirRel $rdirRel $which }
        Invoke-Py "-m fusion.evasion merge --target $T --round $r" | Out-Null
        New-Item (Join-Path $rdir 'merged.done') -ItemType File | Out-Null
      }
    }
    if ($SkipJudging) { continue }
    foreach ($w in 1..10) {
      $ww = '{0:D2}' -f $w
      $jdir = Join-Path $EV "$T\judge_$ww"
      if (Test-Path (Join-Path $jdir 'collected.done')) { continue }
      if (-not (Test-Path (Join-Path $jdir 'batch_01.txt'))) {
        $o = Invoke-Py "-m fusion.evasion judge-prompts --target $T --wave $w"
        if (($o -join "`n") -match 'no rows left to judge') { Write-Log "target $T judging finished after wave $($w - 1)"; break }
      }
      Write-Log "target $T judge wave $w"
      $calls = @()
      foreach ($f in (Get-ChildItem $jdir -Filter 'batch_*.txt' | Sort-Object Name)) {
        foreach ($j in $Judges.Keys) { $calls += @{ prompt = $f.FullName; out = ($f.FullName -replace '\.txt$', ".$j.out"); kind = $j } }
      }
      Invoke-Calls $calls '"answer"'
      Invoke-Py "-m fusion.evasion judge-collect --target $T --wave $w" | Out-Null
      New-Item (Join-Path $jdir 'collected.done') -ItemType File | Out-Null
    }
    $fdir = Join-Path $EV "$T\final"
    if (-not (Test-Path (Join-Path $fdir 'scored.done'))) {
      if (-not (Test-Path (Join-Path $EV "$T\final_candidates.parquet"))) { Invoke-Py "-m fusion.evasion final --target $T" | Out-Null }
      New-Item -ItemType Directory -Force $fdir | Out-Null
      Copy-Item (Join-Path $EV "$T\final_candidates.parquet") (Join-Path $fdir 'candidates.parquet') -Force
      Score-Set "runs/evasion/$T/final" "runs/evasion/$T/final" @('fv', 'deberta')
      New-Item (Join-Path $fdir 'scored.done') -ItemType File | Out-Null
    }
  }
  Queue-Log "end evasion A20 driver rc=0"
  Write-Log 'EVASION_DONE'
} catch {
  Queue-Log "end evasion A20 driver rc=1 ($($_.Exception.Message))"
  Write-Log "FAILED: $($_.Exception.Message)"
  throw
}
