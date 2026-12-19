# ============================================================
# B 组：替代 seen/unseen 类别划分（NEU-DET，HARD_PROTOCOL）
#
# 用途：回答"17 张是不是你这一种类别划分的产物"。做法是把"哪三个类当未见"
#       换成 data/ov_split.py 里早已定义、但此前只写在 limitation 里的备选划分
#       neu_hard（可见 rolled_in_scale/patches/scratches，未见 pitted_surface/
#       inclusion/crazing），其余环节一律不动：
#         同一 5 折图像划分、同类无关 nc=1 底座、同 100 epoch 训练计划、
#         同 iters=75k / lr=5e-4 / bs=8 / --train-backbone / 同支持集 rng。
#
# 三步：
#   1) 用 neu_hard 生成 5 折 OV 视图 → datasets/OV/neuH_fold{f}
#   2) 每折重训类无关底座 → runs/agn_neuH_f{f}_s0/best.pt（约 17 min/折）
#   3) 加密采样 k=10/14/18/20 × 5 种子 × 5 折 → runs/altproto/
#
# 预算：约 0.4 h（视图）+ 1.5 h（底座）+ 1.6 h（微调）。
# 可断点续跑：所有产物存在即跳过。
# ============================================================
$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
$src = Join-Path $work 'datasets\NEU-DET_cv'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\altproto' | Out-Null

$driver = 'runs\altproto\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($f in 0..4) {
    # ---------- 步骤 1：OV 视图 ----------
    $view = "datasets\OV\neuH_fold$f"
    if (-not (Test-Path -LiteralPath "$view\ov_meta.json")) {
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 生成 neu_hard 视图 fold $f") -Encoding utf8
        & $py -m data.ov_split --src "$src\fold$f" --out $view --profile neu_hard *> "runs\altproto\view_f$f.log"
        if (-not (Test-Path -LiteralPath "$view\ov_meta.json")) {
            Add-Content -Path $driver -Value ("[ERR] fold $f 视图生成失败，跳过本折") -Encoding utf8
            continue
        }
    }

    # ---------- 步骤 2：类无关底座 ----------
    $ck = "runs\agn_neuH_f${f}_s0\best.pt"
    if (-not (Test-Path -LiteralPath $ck)) {
        $t0 = Get-Date
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 训练底座 fold $f") -Encoding utf8
        & $py train_ov.py --config configs\agn_neuH.yaml --root $view --name "agn_neuH_f${f}_s0" --epochs 100 *> "runs\agn_neuH_f${f}_s0.log"
        $dt = [int]((Get-Date) - $t0).TotalSeconds
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 底座 fold $f 用时 ${dt}s") -Encoding utf8
    }

    # ---------- 步骤 3：加密采样微调 ----------
    foreach ($k in 10, 14, 18, 20) {
        $iters = 75 * $k
        $out = "runs\altproto\alt_f${f}_k${k}.json"
        if (Test-Path -LiteralPath $out) {
            Add-Content -Path $driver -Value ("[skip] fold $f k=$k 已存在") -Encoding utf8
            continue
        }
        $t0 = Get-Date
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 alt k=$k fold $f iters=$iters") -Encoding utf8
        & $py tools\finetune_cold.py --config configs\agn_neuH.yaml --root $view --shots $k --iters $iters `
            --lr 0.0005 --repeats 5 --seeds 0 1 2 3 4 --amp 0 --bs 8 --train-backbone `
            --ckpt $ck --out $out *> "runs\altproto\alt_f${f}_k${k}.log"
        $dt = [int]((Get-Date) - $t0).TotalSeconds
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 k=$k fold $f 用时 ${dt}s") -Encoding utf8
    }
}

# ---------- 步骤 4：同一划分上的零样本基线（否则交叉点无定义） ----------
# 只跑最强的那一支（YOLO-World v2-s + 类名提示），零样本无需种子。
foreach ($f in 0..4) {
    $out = "runs\altproto\zw_yw_name_f$f.json"
    if (Test-Path -LiteralPath $out) { continue }
    $view = "datasets\OV\neuH_fold$f"
    if (-not (Test-Path -LiteralPath "$view\ov_meta.json")) { continue }
    Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 零样本基线 fold $f") -Encoding utf8
    & $py baselines\eval_yolo_world.py --root $view --split test_unseen --profile neu_hard --prompt-style name --conf 0.001 --out $out *> "runs\altproto\zw_yw_name_f$f.log"
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
