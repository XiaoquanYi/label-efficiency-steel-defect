# ============================================================
# 批量生成 5 折 OV 视图（NEU-DET 与 GC10-DET）
#   用法：powershell -ExecutionPolicy Bypass -File scripts\make_ov_views.ps1
# 说明：图片用硬链接，不额外占空间；标签重映射后写入 datasets/OV/*。
# ============================================================
param(
    [string]$Py = (Get-Command python).Source,
    [string]$SrcDatasets = "datasets"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

foreach ($f in 0..4) {
    Write-Host "=== NEU-DET fold$f ===" -ForegroundColor Cyan
    & $Py -m data.ov_split --src "$SrcDatasets\NEU-DET_cv\fold$f" `
        --out "datasets\OV\neu_fold$f" --profile neu
    if ($LASTEXITCODE -ne 0) { throw "neu fold$f 失败" }

    Write-Host "=== GC10-DET fold$f ===" -ForegroundColor Cyan
    & $Py -m data.ov_split --src "$SrcDatasets\GC10-DET_cv\fold$f" `
        --out "datasets\OV\gc10_fold$f" --profile gc10
    if ($LASTEXITCODE -ne 0) { throw "gc10 fold$f 失败" }
}
Write-Host "[DONE] 10 个 OV 视图已生成到 datasets\OV\" -ForegroundColor Green
