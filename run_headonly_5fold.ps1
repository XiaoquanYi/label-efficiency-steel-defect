# 头-only 适配对照：与主实验同训练计划（iters = 75 x k, lr 5e-4, bs 8, 10 seeds），
# 唯一差别是不加 --train-backbone，即冻结主干与 neck，只训检测头。
# 目的：把表 6 里只有 fold 0 / 3 次重复的对比扩到 5 折 x 10 种子，
# 使"全网络优于只训头"成为可测结论而不是单折观察。
# 可断点续跑：已存在的 json 会跳过。

$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\headonly' | Out-Null

$driver = 'runs\headonly\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($f in 0..4) {
    $root = "datasets\OV\neu_fold$f"
    $ck = "runs\agn_neu_f${f}_s0\best.pt"
    $out = "runs\headonly\head_f${f}_k10.json"
    $log = "runs\headonly\head_f${f}_k10.log"
    if (Test-Path -LiteralPath $out) {
        Add-Content -Path $driver -Value ("[skip] fold $f 已存在") -Encoding utf8
        continue
    }
    $t0 = Get-Date
    Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 fold $f head-only k=10") -Encoding utf8
    & $py tools\finetune_cold.py --config configs\agn_neu.yaml --root $root --shots 10 --iters 750 `
        --lr 0.0005 --repeats 10 --seeds 0 1 2 3 4 5 6 7 8 9 --amp 0 --bs 8 `
        --ckpt $ck --out $out *> $log
    $dt = [int]((Get-Date) - $t0).TotalSeconds
    Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 fold $f 用时 ${dt}s") -Encoding utf8
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
