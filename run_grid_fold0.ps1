# fold0 少样本迁移网格：4 个 k × (迁移 / 从零) 串行
# 统一口径：bs=8、fp32、lr=5e-4、iters=75*k（等价每张 support 图曝光 160 次）
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$ks = @(5, 10, 20, 50)
foreach ($k in $ks) {
    $iters = 75 * $k
    Write-Output "=== k=$k iters=$iters 迁移 ==="
    & $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --shots $k --iters $iters `
        --lr 0.0005 --train-backbone --repeats 1 --amp 0 --bs 8 `
        --out "runs\grid\ft_k$k.json" *> "runs\grid\ft_k$k.log"

    Write-Output "=== k=$k iters=$iters 从零 ==="
    & $py tools\finetune_cold.py --from-scratch --shots $k --iters $iters `
        --lr 0.0005 --train-backbone --repeats 1 --amp 0 --bs 8 `
        --out "runs\grid\scr_k$k.json" *> "runs\grid\scr_k$k.log"
}
Write-Output "GRID_DONE"
