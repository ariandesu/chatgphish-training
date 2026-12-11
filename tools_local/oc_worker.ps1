# Worker: opencode with NVIDIA Nemotron only (user rule). Falls back to Nemotron 3.5 Super if the main model fails.
# Usage: oc_worker.ps1 -Target <relative path the task must create/edit> -Task "<instructions>"
param([Parameter(Mandatory)][string]$Target, [Parameter(Mandatory)][string]$Task)
Set-Location 'F:\Chatgphis training'
$models = @('nvidia/nvidia/nemotron-3-ultra-550b-a55b', 'nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b')
$before = if (Test-Path $Target) { (Get-FileHash $Target).Hash } else { '' }
foreach ($m in $models) {
    $out = opencode run -m $m ($Task + " Edit or create only $Target. Do not run commands other than reading files.") 2>&1 | ForEach-Object { "$_" } |
        Where-Object { $_ -notmatch 'NativeCommandError|RemoteException|opencode\.ps1|^\s*\+ |CategoryInfo|FullyQualified' }
    $after = if (Test-Path $Target) { (Get-FileHash $Target).Hash } else { '' }
    if ($after -and $after -ne $before) {
        Write-Output ("OC_OK {0} via {1} ({2} lines)" -f $Target, $m, (Get-Content $Target).Count)
        $out | Select-Object -Last 3
        exit 0
    }
    Write-Output "OC_NO_CHANGE via $m; trying next model"
    $out | Select-Object -Last 3
}
Write-Output "OC_FAILED $Target"
exit 2
