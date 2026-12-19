# ============================================================
# C 组：head-only 补 k=20
#
# 用途：正文里"只训检测头只能回补全网络增益的约 47%"目前只在 k=10 上测过，
#       属单预算观察。补 k=20 后该结论在两个预算上都成立，才谈得上一般化。
#
# 设计：与 runs/headonly/head_f*_k10.json 完全同参，只把 shots 由 10 改 20、
#       iters 由 750 改 1500；不加 --train-backbone（冻结主干与 neck）。
# 预算：5 折 × 10 种子 = 50 次，约 1 h。
# ============================================================
$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\headonly20' | Out-Null

$driver = 'runs\headonly20\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($f in 0..4) {
    $root = "datasets\OV\neu_fold$f"
    $ck   = "runs\agn_neu_f${f}_s0\best.pt"
    $out  = "runs\headonly20\head_f${f}_k20.json"
    $log  = "runs\headonly20\head_f${f}_k20.log"
    if (Test-Path -LiteralPath $out) {
        Add-Content -Path $driver -Value ("[skip] fold $f 已存在") -Encoding utf8
        continue
    }
    $t0 = Get-Date
    Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 fold $f head-only k=20") -Encoding utf8
    & $py tools\finetune_cold.py --config configs\agn_neu.yaml --root $root --shots 20 --iters 1500 `
        --lr 0.0005 --repeats 10 --seeds 0 1 2 3 4 5 6 7 8 9 --amp 0 --bs 8 `
        --ckpt $ck --out $out *> $log
    $dt = [int]((Get-Date) - $t0).TotalSeconds
    Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 fold $f 用时 ${dt}s") -Encoding utf8
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
