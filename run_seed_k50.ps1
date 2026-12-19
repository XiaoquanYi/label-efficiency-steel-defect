# resume k=50 seed grid (ft + scratch, 3 seeds each)
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot

Write-Output "=== k=50 transfer x3 ==="
& $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --shots 50 --iters 3750 --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out "runs\seed\ft_k50.json" *> "runs\seed\ft_k50.log"

Write-Output "=== k=50 scratch x3 ==="
& $py tools\finetune_cold.py --from-scratch --shots 50 --iters 3750 --lr 0.0005 --train-backbone --repeats 3 --amp 0 --bs 8 --out "runs\seed\scr_k50.json" *> "runs\seed\scr_k50.log"

Write-Output "K50_SEED_DONE"
