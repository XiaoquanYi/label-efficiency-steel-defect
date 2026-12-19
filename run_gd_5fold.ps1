# Grounding-DINO five-fold baseline (fold1..4)
# fold0 already done: tiny/name 0.1552, tiny/full 0.1065, base/name 0.1231
# Run with pwsh 7. ASCII only.

$ErrorActionPreference = 'Continue'
$proj = $PSScriptRoot
$py   = (Get-Command python).Source
Set-Location -LiteralPath $proj

$env:HF_ENDPOINT = 'https://hf-mirror.com'
$outDir = Join-Path $proj 'runs\baselines\5fold'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$cfgs = @(
    @{ m = 'tiny'; p = 'name'; tag = 'gd_tiny_name' },
    @{ m = 'tiny'; p = 'full'; tag = 'gd_tiny_full' },
    @{ m = 'base'; p = 'name'; tag = 'gd_base_name' }
)

$t00 = Get-Date
foreach ($f in 1, 2, 3, 4) {
    foreach ($c in $cfgs) {
        $out = Join-Path $outDir ($c.tag + '_f' + $f + '.json')
        if (Test-Path -LiteralPath $out) {
            Write-Host ("[SKIP] " + $c.tag + " fold" + $f)
            continue
        }
        $log = Join-Path $outDir ($c.tag + '_f' + $f + '.log')
        Write-Host ("[RUN ] " + $c.tag + " fold" + $f + "  " + (Get-Date -Format 'HH:mm:ss'))
        & $py 'baselines\eval_grounding_dino.py' `
            --root ("datasets/OV/neu_fold" + $f) `
            --split test_unseen --profile neu `
            --model $c.m --prompt-style $c.p `
            --out $out *> $log
        if (Test-Path -LiteralPath $out) {
            $j = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
            Write-Host ("       -> mAP50 = " + [math]::Round($j.mAP50, 4))
        } else {
            Write-Host ("       -> FAILED, see " + $log)
        }
    }
}

$mins = [math]::Round(((Get-Date) - $t00).TotalMinutes, 1)
Write-Host ("[DONE] all GD five-fold configs finished in " + $mins + " min")
