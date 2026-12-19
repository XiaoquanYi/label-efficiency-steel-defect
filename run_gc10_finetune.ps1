# GC10 fold0 few-shot validation: k=5/10, transfer vs from-scratch, 1 seed each.
# iters follows the NEU protocol: 75 * k (160 exposures per support image).
# ASCII only.

$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'

$proj = $PSScriptRoot
$py   = (Get-Command python).Source
Set-Location -LiteralPath $proj

$log = Join-Path $proj 'runs\gc10_ft.log'
$ckpt = 'runs\agn_gc10_f0_s0\best.pt'

foreach ($k in 5, 10) {
    $iters = 75 * $k

    # transfer: start from the class-agnostic GC10 detector
    $outFt = "runs\gc10_ft_k$k" + '.json'
    if (-not (Test-Path -LiteralPath $outFt)) {
        Write-Host "[RUN] transfer k=$k iters=$iters $(Get-Date -Format 'HH:mm:ss')"
        & $py 'tools\finetune_cold.py' `
            --config 'configs\agn_gc10.yaml' `
            --root 'datasets/OV/gc10_fold0' `
            --ckpt $ckpt `
            --shots $k --iters $iters --repeats 1 `
            --bs 8 --lr 5e-4 --out $outFt *>> $log
    }

    # from scratch: same k images, no pretrained weights
    $outScr = "runs\gc10_scr_k$k" + '.json'
    if (-not (Test-Path -LiteralPath $outScr)) {
        Write-Host "[RUN] scratch  k=$k iters=$iters $(Get-Date -Format 'HH:mm:ss')"
        & $py 'tools\finetune_cold.py' `
            --config 'configs\agn_gc10.yaml' `
            --root 'datasets/OV/gc10_fold0' `
            --from-scratch `
            --shots $k --iters $iters --repeats 1 `
            --bs 8 --lr 5e-4 --out $outScr *>> $log
    }
}

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath (Join-Path $proj 'runs\gc10_ft.done') -Encoding utf8
