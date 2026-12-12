# cmdc as a read-only coder that returns a unified diff; this script checks and applies it with git apply.
# cmdc cannot write files without --yolo (not used), so it only reads files and prints the patch.
# Usage: cmdc_patch.ps1 -Task "instructions..." [-Model qwen/qwen3.7-flash] [-MaxTurns 40]
param(
    [Parameter(Mandatory)] [string] $Task,
    [string] $Model = 'qwen/qwen3.8-flash',
    [int] $MaxTurns = 40
)
Set-Location 'F:\Chatgphis training'
$prompt = "$Task You cannot write files: read the files you need, then output ONE unified diff (git diff format, paths a/<path> and b/<path> relative to the repo root, correct @@ hunk headers with accurate line counts, at least 3 lines of unchanged context per hunk, and context lines copied exactly from the current file) between a line containing only <<<PATCH_BEGIN>>> and a line containing only <<<PATCH_END>>>, with no code fences inside. After the end marker, list your changes in at most five lines. Do not run commands."
$raw = cmdc -p $prompt -m $Model --skip-onboarding --no-session -t --max-turns $MaxTurns 2>&1 | ForEach-Object { "$_" }
$text = $raw -join "`n"
$m = [regex]::Match($text, '(?s)<<<PATCH_BEGIN>>>\r?\n(.*?)\r?\n<<<PATCH_END>>>')
if (-not $m.Success) { Write-Output "CMDC_PATCH_FAILED: no marked patch"; $raw | Select-Object -Last 12; exit 2 }
$patch = 'runs\audit\cmdc_last.patch'
[IO.File]::WriteAllText((Join-Path (Get-Location) $patch), (($m.Groups[1].Value -replace "`r`n", "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
$check = git apply --check --recount --whitespace=nowarn $patch 2>&1
if ($LASTEXITCODE -ne 0) { Write-Output "CMDC_PATCH_REJECTED:"; $check | Select-Object -First 8; exit 3 }
git apply --recount --whitespace=nowarn $patch
Write-Output "CMDC_PATCH_OK"; git diff --stat
($text.Substring($m.Index + $m.Length)).Trim() -split "`n" | Select-Object -First 6
