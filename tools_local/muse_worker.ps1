# Coding worker: opencode with Muse Ember 1.1 on the Meta API, restricted by tools_local/opencode_worker.json (never --auto).
param([Parameter(Mandatory)] [string] $TaskFile, [string] $Model = 'meta/muse-ember-1.1', [string] $Out = 'runs\audit\muse_last.txt')
Set-Location 'F:\Chatgphis training'
$env:OPENCODE_CONFIG = 'F:\Chatgphis training\tools_local\opencode_worker.json'
$p = "Read the file $TaskFile and do exactly what it says. Edit the files directly with your edit and write tools. Read every file before you change it. The only command you may run is: wsl -e bash tools_local/worker_check.sh (it compiles the code and runs the tests); run it at the end and fix what fails. Finish with a list of the changes, at most ten lines."
$raw = opencode run --standalone --archived -m $Model $p 2>&1 | ForEach-Object { "$_" -replace ([string][char]27 + '\[[0-9;]*m'), '' }
[IO.File]::WriteAllText((Join-Path (Get-Location) $Out), ($raw -join "`n"), (New-Object Text.UTF8Encoding $false))
$raw | Select-Object -Last 25
git status --short
