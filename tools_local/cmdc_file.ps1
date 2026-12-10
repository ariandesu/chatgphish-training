# Run cmdc as the worker and save the complete file it prints between markers.
# Usage: cmdc_file.ps1 -Target fusion/features.py -Task "instructions..."
param(
    [Parameter(Mandatory)] [string] $Target,
    [Parameter(Mandatory)] [string] $Task,
    [string] $Model = 'deepseek/deepseek-v4.1-flash',
    [int] $MaxTurns = 30
)
$ErrorActionPreference = 'Stop'
Set-Location 'F:\Chatgphis training'
$prompt = "$Task Do not write or edit any file and do not run commands. Output the COMPLETE final content of $Target exactly once, between a line containing only <<<FILE_BEGIN>>> and a line containing only <<<FILE_END>>>, with nothing else between those markers (no code fences). After the end marker, list your changes in at most five lines."
$raw = cmdc -p $prompt -m $Model --skip-onboarding --no-session -t --max-turns $MaxTurns 2>&1 | ForEach-Object { "$_" }
$text = $raw -join "`n"
$m = [regex]::Match($text, '(?s)<<<FILE_BEGIN>>>\r?\n(.*?)\r?\n<<<FILE_END>>>')
if (-not $m.Success) {
    Write-Output "CMDC_FILE_FAILED: no marked file in output"
    $raw | Select-Object -Last 15
    exit 2
}
$body = $m.Groups[1].Value
$dest = Join-Path 'F:\Chatgphis training' $Target
New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
if (Test-Path $dest) { Copy-Item $dest "$dest.bak" -Force }
[IO.File]::WriteAllText($dest, ($body -replace "`r`n", "`n") + "`n", (New-Object Text.UTF8Encoding $false))
Write-Output ("CMDC_FILE_OK {0} ({1} lines)" -f $Target, ($body -split "`n").Count)
($text.Substring($m.Index + $m.Length)).Trim() -split "`n" | Select-Object -First 6
