# Cross-dataset cold start: NEU-trained class-agnostic detector -> GC10 (10 classes).
# k = 3 and 5 (k=10 impossible: rolled_pit has only 7 test images).
# iters = 75 * k, consistent with the NEU protocol.
# ASCII only.

$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'

$proj = $PSScriptRoot
$py   = (Get-Command python).Source
Set-Location -LiteralPath $proj

$log  = Join-Path $proj 'runs\cross_ft.log'
$ckpt = 'runs\agn_neu_f0_s0\best.pt'

foreach ($k in 3, 5) {
    $iters = 75 * $k

    $outFt = "runs\cross_ft_k$k" + '.json'
    if (-not (Test-Path -LiteralPath $outFt)) {
        Write-Host "[RUN] cross transfer k=$k iters=$iters $(Get-Date -Format 'HH:mm:ss')"
        & $py 'tools\finetune_cold.py' `
            --config 'configs\agn_gc10all.yaml' `
            --root 'datasets/OV/gc10_all' `
            --ckpt $ckpt `
            --shots $k --iters $iters --repeats 1 `
            --bs 8 --lr 5e-4 --out $outFt *>> $log
    }

    $outScr = "runs\cross_scr_k$k" + '.json'
    if (-not (Test-Path -LiteralPath $outScr)) {
        Write-Host "[RUN] cross scratch  k=$k iters=$iters $(Get-Date -Format 'HH:mm:ss')"
        & $py 'tools\finetune_cold.py' `
            --config 'configs\agn_gc10all.yaml' `
            --root 'datasets/OV/gc10_all' `
            --from-scratch `
            --shots $k --iters $iters --repeats 1 `
            --bs 8 --lr 5e-4 --out $outScr *>> $log
    }
}

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath (Join-Path $proj 'runs\cross_ft.done') -Encoding utf8
