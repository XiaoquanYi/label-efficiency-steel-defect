$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot
$py = (Get-Command python).Source
$env:PYTHONIOENCODING = "utf-8"

New-Item -ItemType Directory -Force -Path "runs\repro" | Out-Null

foreach ($i in 1..10) {
    $out = "runs\repro\k10_r$i.json"
    if (Test-Path $out) { continue }
    & $py tools\finetune_cold.py --ckpt runs\agn_neu_f0_s0\best.pt --root datasets/OV/neu_fold0 `
        --shots 10 --iters 750 --lr 0.0005 --repeats 1 --train-backbone --amp 0 --bs 8 `
        --out $out *> "runs\repro\k10_r$i.log"
    $line = (Get-Content "runs\repro\k10_r$i.log" -Encoding utf8 | Select-String "mAP50" | Select-Object -Last 1)
    Write-Output "[r$i] $line"
}
Write-Output "[DONE] all repeats"
