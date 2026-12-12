# cmdc as a read-only coder that returns exact search/replace edits; this script applies them.
# cmdc cannot write files without --yolo (never used). Each OLD block must occur exactly once in its file.
# Usage: cmdc_edit.ps1 -Task "instructions..." [-Model qwen/qwen3.8-flash] [-MaxTurns 40]
param(
    [string] $Task = "",
    [switch] $FromRaw,
    [string] $Model = 'qwen/qwen3.8-flash',
    [int] $MaxTurns = 40
)
Set-Location 'F:\Chatgphis training'
$fmt = "You cannot write files. Read the files you need, then output your changes ONLY as edit blocks in exactly this format, one block per change: a line '<<<EDIT path/relative/to/repo>>>', then a line '<<<OLD>>>', then the exact existing text to replace (copied character for character from the current file, enough lines to be unique in that file), then a line '<<<NEW>>>', then the replacement text, then a line '<<<END>>>'. To add new code, use an OLD block of existing lines and repeat them in NEW with the new code added before or after them. No code fences. After the last block, list your changes in at most five lines. Do not run commands."
if ($FromRaw) { $text = [IO.File]::ReadAllText((Join-Path (Get-Location) "runs\audit\cmdc_last_raw.txt")); $raw = $text -split "`n" } else {
$raw = cmdc -p "$Task $fmt" -m $Model --skip-onboarding --no-session -t --max-turns $MaxTurns 2>&1 | ForEach-Object { "$_" }
$text = ($raw -join "`n") -replace "`r`n", "`n"
[IO.File]::WriteAllText((Join-Path (Get-Location) "runs\audit\cmdc_last_raw.txt"), $text, (New-Object Text.UTF8Encoding $false))
}
$blocks = [regex]::Matches($text, '(?s)<<<(?:EDIT:?\s*)?[`"]?((?!OLD|NEW|END)[^>`"\n]+?)[`"]?\s*(?:>>>)?[ \t]*\n\s*<<<OLD(?:>>>)?[ \t]*\n(.*?)\n\s*<<<NEW(?:>>>)?[ \t]*\n(.*?)\n?\s*<<<END(?:>>>)?')
if ($blocks.Count -eq 0) { Write-Output "CMDC_EDIT_FAILED: no edit blocks"; $raw | Select-Object -Last 12; exit 2 }
# Validate every block first; apply only if all are valid.
$plan = @()
$contents = @{}
foreach ($b in $blocks) {
    $path = $b.Groups[1].Value.Trim(); $old = $b.Groups[2].Value; $new = $b.Groups[3].Value
    $full = Join-Path (Get-Location) $path
    if (-not $contents.ContainsKey($path)) {
        if (-not (Test-Path $full)) { Write-Output "CMDC_EDIT_REJECTED: missing file $path"; exit 3 }
        $contents[$path] = ([IO.File]::ReadAllText($full)) -replace "`r`n", "`n"
    }
    $count = ([regex]::Matches($contents[$path], [regex]::Escape($old))).Count
    if ($count -ne 1) { Write-Output "CMDC_EDIT_REJECTED: OLD text found $count times in $path"; ($old -split "`n" | Select-Object -First 4); exit 3 }
    $contents[$path] = $contents[$path].Replace($old, $new)
    $plan += $path
}
foreach ($path in ($plan | Select-Object -Unique)) {
    [IO.File]::WriteAllText((Join-Path (Get-Location) $path), $contents[$path], (New-Object Text.UTF8Encoding $false))
}
Write-Output ("CMDC_EDIT_OK ({0} blocks)" -f $blocks.Count); git diff --stat
$tail = $text.Substring($blocks[$blocks.Count - 1].Index + $blocks[$blocks.Count - 1].Length).Trim()
$tail -split "`n" | Select-Object -First 6
