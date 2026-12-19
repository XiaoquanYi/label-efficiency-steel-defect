# ============================================================
# NEU 主实验批量运行：5 折 × N 种子，训练 + 评测一条龙
#   powershell -ExecutionPolicy Bypass -File scripts\run_neu_5fold.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_neu_5fold.ps1 -Seeds 0 -Epochs 5   # 先试跑
#
# 说明：
#   * 每组结果在 runs\<name>\，评测结果 <name>\ov_eval.json
#   * 已存在 best.pt 且目录里有 ov_eval.json 的组会自动跳过（可断点续跑）
#   * 单折 100 epoch 在 4060 上约 55~60 分钟（716 图/折，含教师编码开销）
# ============================================================
param(
    [string]$Py = (Get-Command python).Source,
    [string]$Config = "configs\ov_neu.yaml",
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Epochs = 100,
    [string]$Device = "cuda"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
# 教师权重下载走镜像（国内直连 huggingface.co 会超时）
$env:HF_ENDPOINT = "https://hf-mirror.com"

foreach ($f in $Folds) {
    foreach ($s in $Seeds) {
        $name = "ov_neu_f${f}_s${s}"
        $outDir = Join-Path "runs" $name
        $evalJson = Join-Path $outDir "ov_eval.json"
        if ((Test-Path -LiteralPath $evalJson)) {
            Write-Host "[SKIP] $name 已完成" -ForegroundColor DarkGray
            continue
        }
        Write-Host "===== 训练 $name =====" -ForegroundColor Cyan
        & $Py train_ov.py --config $Config --root "datasets\OV\neu_fold$f" `
            --seed $s --epochs $Epochs --device $Device --name $name
        if ($LASTEXITCODE -ne 0) { Write-Host "[FAIL] 训练 $name" -ForegroundColor Red; continue }

        Write-Host "===== 评测 $name =====" -ForegroundColor Cyan
        & $Py test_ov.py --config $Config --ckpt "$outDir\best.pt" `
            --root "datasets\OV\neu_fold$f" --device $Device
        if ($LASTEXITCODE -ne 0) { Write-Host "[FAIL] 评测 $name" -ForegroundColor Red }
    }
}
Write-Host "[DONE] 全部完成，结果在 runs\ov_neu_f*_s*\" -ForegroundColor Green
