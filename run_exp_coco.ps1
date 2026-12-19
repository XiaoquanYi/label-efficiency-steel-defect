# ============================================================
# A 组：COCO 预训练同架构少样本对照
#
# 用途：回答审稿人一定会问的那句话——"我为什么不直接拿一个公开预训练检测器
#       在 k 张标注上微调？"
#
# 设计：与主实验（runs/folds/ft_*.json）逐项对齐，唯一变量是**初始权重**
#       - 主实验：本领域类无关底座 runs/agn_neu_f{f}_s0/best.pt（nc=1）
#       - 本组  ：公开 COCO 权重 yolov8s.pt（nc=80 → 检测头按 nc=3 重建）
#       同架构（yolov8s.yaml + 同一 FreqDecoupledDetector）、同 iters=75k、
#       同 lr=5e-4 SGD、同 bs=8、同 --train-backbone、同支持集 rng(4000+rep)、
#       同 strict mAP50 评测（排除 support 图）。故差异只能归因于预训练来源。
#
# 预算：4 个 k × 5 折 × 5 种子 = 100 次，约 1.5–2 h。
# 可断点续跑：已存在的 json 跳过。
# ============================================================
$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\coco' | Out-Null

$driver = 'runs\coco\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($k in 5, 10, 20, 50) {
    $iters = 75 * $k
    foreach ($f in 0..4) {
        $root = "datasets\OV\neu_fold$f"
        $out  = "runs\coco\coco_f${f}_k${k}.json"
        $log  = "runs\coco\coco_f${f}_k${k}.log"
        if (Test-Path -LiteralPath $out) {
            Add-Content -Path $driver -Value ("[skip] k=$k fold $f 已存在") -Encoding utf8
            continue
        }
        $t0 = Get-Date
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 COCO k=$k fold $f iters=$iters") -Encoding utf8
        & $py tools\finetune_cold.py --config configs\agn_neu.yaml --root $root --shots $k --iters $iters `
            --lr 0.0005 --repeats 5 --seeds 0 1 2 3 4 --amp 0 --bs 8 --train-backbone `
            --pretrained yolov8s.pt --out $out *> $log
        $dt = [int]((Get-Date) - $t0).TotalSeconds
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 k=$k fold $f 用时 ${dt}s") -Encoding utf8
    }
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
