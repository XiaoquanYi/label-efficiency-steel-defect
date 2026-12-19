# 用更大的 YOLO-World 档位（m）复核"最强零样本基线"结论
param(
    [string]$Py = (Get-Command python).Source,
    [string]$W  = "yolov8m-worldv2.pt",
    [string]$Tag = "yw_m_name"
)
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
foreach ($f in 0..4) {
    $root = "datasets\OV\neu_fold$f"
    $out  = "runs\baselines\5fold\${Tag}_f$f.json"
    if (Test-Path $out) { Write-Host "[skip] $out"; continue }
    Write-Host "########## fold $f ##########" -ForegroundColor Cyan
    & $Py baselines\eval_yolo_world.py --root $root --split test_unseen --profile neu `
        --prompt-style name --weights $W --out $out
}
Write-Host "[DONE]" -ForegroundColor Green
