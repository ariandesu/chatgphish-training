# Paper-readiness audit via cmdc (Command Code CLI), cheapest paid model, one fresh run per reviewer, read-only.
# cmdc needs single-line prompts. Default permission mode: it can read files but not write or run commands.
param([string[]]$Only = @(), [string]$Model = 'qwen/qwen3.7-flash')
Set-Location 'F:\Chatgphis training'
$out = 'runs\audit'
$egm = 'tools/elephant-goldfish-model'
$common = "Mode: REVIEW. Target: runs/audit/notebook_export.md, a text export of notebooks/ChatGPhish_FusionNN_training.ipynb (markdown cells, code cells and their recorded outputs). " +
  "The question: is this notebook up to the mark to be published as an IEEE conference paper (or as the companion artifact of one)? Judge against IEEE conference expectations: clear contribution, related work, method description, reproducibility, correct statistics, honest limitations, figures and tables with captions, references. " +
  "You may also read TRAINING_PLAN.md (the IEEE-style paper draft and frozen spec with dated amendments in Appendix D), results/*.md and the code in fusion/ to check claims. " +
  "STRICTLY READ-ONLY: do not create, edit or delete any file and do not run commands; put your whole review in your reply. " +
  "Output a findings list; for each finding give severity (Blocker / Major / Minor), the cell number or file:line, the exact quoted text or number at issue, what is wrong, and the fix. End with a verdict: Ready / Ready with minor revisions / Major revisions / Not ready."
$jobs = [ordered]@{
  'egm_comprehension' = "Read $egm/agents/comprehension.md and adopt that persona. $common"
  'egm_structural'    = "Read $egm/agents/structural.md and adopt that persona. $common"
  'egm_style'         = "Read $egm/agents/style.md and adopt that persona. $common"
  'egm_codebase'      = "Read $egm/agents/codebase_details.md and adopt that persona. Focus on whether every number and claim in the notebook matches results/*.md, runs/ outputs and the code in fusion/. $common"
  'egm_design'        = "Read $egm/agents/design_critic.md and adopt that persona, acting as a hostile IEEE program-committee reviewer of the methodology: leakage, statistics, baselines, threshold selection, generalisation design, overclaiming. $common"
  'ocr_review'        = "Act as the Open Code Review (ocr-review skill) reviewer. Read C:/Users/USER/.agents/skills/ocr-review/SKILL.md for the procedure, runs/audit/ocr_rules.md for the review rules (already fetched with ocr delegate rule for the working-tree changes) and runs/audit/ocr_diff.patch for the diff (git diff HEAD over the changed files). Read full files in the repo when you need context. Follow the rules strictly (precision over recall) and review only the changed lines, focusing on correctness of the notebook builder and analysis code and whether cells could silently show wrong or stale numbers. Output findings with file:line (checked against the actual file), severity (blocking / non-blocking), the issue and a suggested fix; if there are no real issues, say so. Read-only: do not edit any file and do not run commands."
}
function Test-Good([string]$body) {
  return ($body.Length -gt 3000) -and ($body -notmatch 'Insufficient credits|rate limit|429')
}
foreach ($k in $jobs.Keys) {
  if ($Only.Count -gt 0 -and $Only -notcontains $k) { continue }
  $done = $false
  foreach ($round in 1..2) {
    $txt = cmdc -p $jobs[$k] -m $Model --skip-onboarding --no-session --max-turns 60 2>&1 | ForEach-Object { "$_" } |
      Where-Object { $_ -notmatch 'NativeCommandError|RemoteException|CategoryInfo|FullyQualified|^\s*\+ ' }
    $body = ($txt -join "`n")
    if (Test-Good $body) { "# $k via cmdc $Model`n`n$body" | Set-Content -Encoding utf8 "$out\$k.md"; "OK $k round $round ($($body.Length) chars)"; $done = $true; break }
    "retry $k (round $round, $($body.Length) chars)"
    "# FAILED attempt $k`n`n$body" | Set-Content -Encoding utf8 "$out\$k.failed.md"
    Start-Sleep -Seconds 60
  }
  if (-not $done) { "FAILED $k" }
}
