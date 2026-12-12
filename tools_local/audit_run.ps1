# Paper-readiness audit: OCR + Elephant-Goldfish personas, each a fresh opencode run on Nemotron (read-only).
param([string[]]$Only = @())
Set-Location 'F:\Chatgphis training'
$out = 'runs\audit'
$models = @('nvidia/nvidia/nemotron-3-ultra-550b-a55b', 'nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b')
$egm = 'tools/elephant-goldfish-model'
$common = "Mode: REVIEW. Target: runs/audit/notebook_export.md, a text export of notebooks/ChatGPhish_FusionNN_training.ipynb (markdown cells, code cells and their recorded outputs). " +
  "The question: is this notebook up to the mark to be published as an IEEE conference paper (or as the companion artifact of one)? Judge against IEEE conference expectations: clear contribution, related work, method description, reproducibility, correct statistics, honest limitations, figures and tables with captions, references. " +
  "You may also read TRAINING_PLAN.md (the IEEE-style paper draft and frozen spec), results/*.md and the code in fusion/ to check claims. " +
  "STRICTLY READ-ONLY: do not create, edit or delete any file (never use the write or edit tools; put your whole review in your reply) and do not run commands. " +
  "Output a findings list; for each finding give severity (Blocker / Major / Minor), the cell number or file:line, the exact quoted text or number at issue, what is wrong, and the fix. End with a verdict: Ready / Ready with minor revisions / Major revisions / Not ready."
$jobs = [ordered]@{
  'egm_comprehension' = "Read $egm/agents/comprehension.md and adopt that persona. $common"
  'egm_structural'    = "Read $egm/agents/structural.md and adopt that persona. $common"
  'egm_style'         = "Read $egm/agents/style.md and adopt that persona. $common"
  'egm_codebase'      = "Read $egm/agents/codebase_details.md and adopt that persona. Focus on whether every number and claim in the notebook matches results/*.md, runs/ outputs and the code in fusion/. $common"
  'egm_design'        = "Read $egm/agents/design_critic.md and adopt that persona, acting as a hostile IEEE program-committee reviewer of the methodology: leakage, statistics, baselines, threshold selection, generalisation design, overclaiming. $common"
  'ocr_review'        = "Use the ocr-review skill to review my changes --from ea33629~1 restricted to notebooks/, fusion/report.py, fusion/extra_eval.py, fusion/trainloop.py, fusion/selection_check.py and fusion/bipia.py. Focus on correctness of the notebook builder code and whether cells could silently show wrong or stale numbers. Do not edit any files."
}
# Sequential, so the NVIDIA API is not rate-limited (HTTP 429). A run counts as failed if it ends in a provider error or is short.
function Test-Good([string]$body) {
  $plain = $body -replace ([string][char]27 + '\[[0-9;]*m'), ''
  return ($plain.Length -gt 4000) -and ($plain -notmatch 'Error: Provider request failed')
}
foreach ($k in $jobs.Keys) {
  if ($Only.Count -gt 0 -and $Only -notcontains $k) { continue }
  $done = $false
  foreach ($round in 1..3) {
    foreach ($m in $models) {
      $txt = opencode run -m $m $jobs[$k] 2>&1 | ForEach-Object { "$_" } |
        Where-Object { $_ -notmatch 'NativeCommandError|RemoteException|opencode\.ps1|^\s*\+ |CategoryInfo|FullyQualified' }
      $body = ($txt -join "`n")
      if (Test-Good $body) { "# $k via $m`n`n$body" | Set-Content -Encoding utf8 "$out\$k.md"; "OK $k $m round $round"; $done = $true; break }
      "retry $k ($m, round $round)"
    }
    if ($done) { break }
    Start-Sleep -Seconds 120
  }
  if (-not $done) { "FAILED $k" }
  Start-Sleep -Seconds 20
}
