# 5-fold grid, folds 1..4 (fold0 already done)
# Step 1: train class-agnostic detector per fold (clean starting point, no leakage)
# Step 2: 4 k values x (transfer / from-scratch) x 3 seeds per fold
# Resume-safe: skips any output json that already exists
$py = (Get-Command python).Source
$work = $PSScriptRoot
Set-Location -LiteralPath $work
New-Item -ItemType Directory -Force -Path 'runs\folds' | Out-Null

foreach ($f in 1..4) {
    $dataRoot = "datasets\OV\neu_fold$f"
    $agnName = "agn_neu_f${f}_s0"
    $agnCk = "runs\$agnName\best.pt"

    if (-not (Test-Path $agnCk)) {
        Write-Output "=== fold$f : agn pretrain ==="
        & $py train_ov.py --config configs\agn_neu.yaml --root $dataRoot --name $agnName --epochs 100 *> "runs\agn_neu_f${f}_s0.log"
    } else {
        Write-Output "=== fold$f : agn exists, skip ==="
    }

    foreach ($k in 5, 10, 20, 50) {
        $iters = 75 * $k

        $ftOut = "runs\folds\ft_f${f}_k$k.json"
        if (-not (Test-Path $ftOut)) {
            Write-Output "=== fold$f k=$k transfer ==="
            & $py tools\finetune_cold.py --ckpt $agnCk --root $dataRoot --shots $k --iters $iters --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out $ftOut *> "runs\folds\ft_f${f}_k$k.log"
        }

        $scOut = "runs\folds\scr_f${f}_k$k.json"
        if (-not (Test-Path $scOut)) {
            Write-Output "=== fold$f k=$k scratch ==="
            & $py tools\finetune_cold.py --from-scratch --root $dataRoot --shots $k --iters $iters --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out $scOut *> "runs\folds\scr_f${f}_k$k.log"
        }
    }
}
Write-Output "FOLDS_DONE"
