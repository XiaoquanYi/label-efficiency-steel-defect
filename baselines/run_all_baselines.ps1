# ============================================================
# 一次性跑完全部开放词汇基线（Table 2 右半边需要的数字）
#   powershell -ExecutionPolicy Bypass -File baselines\run_all_baselines.ps1
#   powershell -ExecutionPolicy Bypass -File baselines\run_all_baselines.ps1 -Split test_vis
#
# 输出：runs\baselines\*.json，最后用 baselines\summarize_baselines.py 汇总成表
# 耗时参考（4060 Laptop）：YOLO-World 180 图 ≈ 40s；Grounding-DINO-tiny 180 图 ≈ 3~5 min；
#                          Grounding-DINO-base ≈ 8~12 min
# ============================================================
param(
    [string]$Py = (Get-Command python).Source,
    [string]$Root = "datasets\OV\neu_fold0",
    [string]$Split = "test_unseen",
    [string]$Profile = "neu"
)
$ErrorActionPreference = "Continue"
# 注意：变量名不能叫 $root —— PowerShell 变量不区分大小写，会和 -Root 参数互相覆盖
$projRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projRoot

Write-Host "########## YOLO-World v2-s ##########" -ForegroundColor Cyan
foreach ($st in "name", "full") {
    & $Py baselines\eval_yolo_world.py --root $Root --split $Split --profile $Profile --prompt-style $st
}

Write-Host "########## Grounding-DINO-tiny ##########" -ForegroundColor Cyan
foreach ($st in "name", "full") {
    & $Py baselines\eval_grounding_dino.py --root $Root --split $Split --profile $Profile `
        --model tiny --prompt-style $st
}

Write-Host "########## Grounding-DINO-base ##########" -ForegroundColor Cyan
& $Py baselines\eval_grounding_dino.py --root $Root --split $Split --profile $Profile `
    --model base --prompt-style name

Write-Host "[DONE] 结果在 runs\baselines\" -ForegroundColor Green
