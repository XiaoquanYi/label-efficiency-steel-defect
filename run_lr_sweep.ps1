# lr sweep at bs=8, k=50 fixed, iters=3750 fixed
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$lrs = @('0.00025', '0.001', '0.002')
foreach ($lr in $lrs) {
    Write-Output "=== lr=$lr k=50 ==="
    & $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --shots 50 --iters 3750 --lr $lr --train-backbone --repeats 1 --amp 0 --bs 8 --out "runs\lr\k50_lr$lr.json" *> "runs\lr\k50_lr$lr.log"
}
Write-Output "LR_SWEEP_DONE"
