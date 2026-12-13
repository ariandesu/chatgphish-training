# Blind LLM label review (A14): one cmdc run per reviewer model, read-only, output captured to runs/label_review/<model>.txt
param([string] $Model)
Set-Location 'F:\Chatgphis training'
$safe = $Model -replace '[^a-zA-Z0-9.-]', '_'
$p = "Read tools_local/label_review/instructions.md and runs/label_review/items.txt and do the labelling task described in the instructions for all 300 items. Do not read any other file. Do not run commands. Output only the 300 lines."
$raw = cmdc -p $p -m $Model --skip-onboarding --no-session -t --max-turns 10 2>&1 | ForEach-Object { "$_" }
[IO.File]::WriteAllText("F:\Chatgphis training\runs\label_review\$safe.txt", ($raw -join "`n"), (New-Object Text.UTF8Encoding $false))
Write-Output "$Model lines: $(($raw | Select-String -Pattern '^R\d{3},').Count)"
