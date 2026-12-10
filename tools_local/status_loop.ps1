# Every 5 minutes: collect training status and have opencode (Nemotron) write a short update.
# Shown in the Terminal panel and appended to runs/STATUS.md. Stop with Ctrl-C.
$root = 'F:\Chatgphis training'
$model = 'nvidia/nvidia/nemotron-3-ultra-550b-a55b'
$fallback = 'nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b'
New-Item -ItemType Directory -Force "$root\runs" | Out-Null
while ($true) {
    $facts = @()
    $facts += "time: " + (Get-Date -Format 'yyyy-MM-dd HH:mm')
    $facts += "last commit: " + (git -C $root log --oneline -1 2>$null)
    $facts += "fusion files: " + ((Get-ChildItem "$root\fusion" -File -ErrorAction SilentlyContinue | ForEach-Object Name) -join ', ')
    $runs = Get-ChildItem "$root\runs" -Recurse -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 6
    $facts += "newest run files: " + (($runs | ForEach-Object { $_.FullName.Replace("$root\", '') + ' (' + $_.LastWriteTime.ToString('HH:mm') + ')' }) -join '; ')
    $logs = Get-ChildItem "$root\runs" -Recurse -Filter *.log -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 2
    foreach ($l in $logs) { $facts += "log " + $l.Name + " tail: " + ((Get-Content $l.FullName -Tail 3 -ErrorAction SilentlyContinue) -join ' / ') }
    $gpu = wsl -e nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>$null
    $facts += "GPU (util, mem, temp): " + $gpu
    $procs = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'cmdc|node|opencode|python|wsl' } | Group-Object ProcessName | ForEach-Object { $_.Name + 'x' + $_.Count }
    $facts += "processes: " + ($procs -join ', ')
    $text = ($facts -join ' || ') -replace '"', "'"
    $prompt = "You are a status reporter for an ML training run. Using ONLY these facts, write a 2-3 line plain-English progress update (what is running, what finished, anything that looks wrong). No tools, no files. Facts: $text"
    $out = opencode run -m $model $prompt 2>$null | Where-Object { $_ -notmatch '^\s*>|^\s*$' } | Select-Object -Last 4
    if (-not $out) { $out = opencode run -m $fallback $prompt 2>$null | Where-Object { $_ -notmatch '^\s*>|^\s*$' } | Select-Object -Last 4 }
    if (-not $out) { $out = "(status model unavailable) " + $text }
    $block = "### " + (Get-Date -Format 'yyyy-MM-dd HH:mm') + "`n" + (($out -join "`n") -replace '\x1b\[[0-9;]*m', '') + "`n"
    Write-Host $block -ForegroundColor Cyan
    Add-Content -Path "$root\runs\STATUS.md" -Value $block -Encoding utf8
    Start-Sleep -Seconds 300
}
