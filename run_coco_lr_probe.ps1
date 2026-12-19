# ============================================================
# COCO 起点 · 学习率复核（回答"你的 COCO 基线被小学习率压住了"）
#
# 背景：A 组把初始权重换成 COCO 预训练后，四个预算全面落后（k=50 差 23.1 点）。
#       唯一可攻击的点是我们把 lr 固定在 5e-4（为了只留一个变量）。审稿人会说
#       COCO 权重需要更大的 lr 才能适配。
#
# 做法：保持 A 组的一切不变，只把 lr 提到 0.01（ultralytics 训练默认值，相当于
#       主实验的 20 倍），只跑最具决定性的 k=20。若 20 倍 lr 下仍低于主实验的
#       22.29，则该质疑被这一侧的限制性检验排除；若反超，则 A 组结论必须作废。
#
# 预算：5 折 × 5 种子 = 25 次，约 1.5 h。
# ============================================================
$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\coco_lr' | Out-Null

$driver = 'runs\coco_lr\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($lrTag in @(@{tag = 'lr01'; lr = '0.01'}, @{tag = 'lr002'; lr = '0.002'})) {
    foreach ($f in 0..4) {
        $out = "runs\coco_lr\$($lrTag.tag)_f${f}_k20.json"
        if (Test-Path -LiteralPath $out) {
            Add-Content -Path $driver -Value ("[skip] $($lrTag.tag) fold $f 已存在") -Encoding utf8
            continue
        }
        $t0 = Get-Date
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 lr=$($lrTag.lr) fold $f") -Encoding utf8
        & $py tools\finetune_cold.py --config configs\agn_neu.yaml --root "datasets\OV\neu_fold$f" `
            --shots 20 --iters 1500 --lr $($lrTag.lr) --repeats 5 --seeds 0 1 2 3 4 --amp 0 --bs 8 `
            --train-backbone --pretrained yolov8s.pt --out $out *> "runs\coco_lr\$($lrTag.tag)_f${f}_k20.log"
        $dt = [int]((Get-Date) - $t0).TotalSeconds
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 fold $f 用时 ${dt}s") -Encoding utf8
    }
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
