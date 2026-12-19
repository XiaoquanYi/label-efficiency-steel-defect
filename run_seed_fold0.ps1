# fold0 3-seed grid, frozen protocol: bs=8, lr=5e-4, fp32, iters=75*k, full unfreeze
# seeds are 4000/4001/4002 via --repeats 3 (shared seed across configs => paired t-test ready)
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot

$ks = @(5, 10, 20, 50)
foreach ($k in $ks) {
    $iters = 75 * $k
    Write-Output "=== k=$k iters=$iters transfer x3 ==="
    & $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --shots $k --iters $iters --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out "runs\seed\ft_k$k.json" *> "runs\seed\ft_k$k.log"

    Write-Output "=== k=$k iters=$iters scratch x3 ==="
    & $py tools\finetune_cold.py --from-scratch --shots $k --iters $iters --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out "runs\seed\scr_k$k.json" *> "runs\seed\scr_k$k.log"
}
Write-Output "SEED_GRID_DONE"
