# 跨域冷启动补齐种子：NEU-DET fold0 起点 -> GC10-DET 十类，k=3/5，各 10 个种子
$ErrorActionPreference = "Stop"
$py = (Get-Command python).Source
$root = $PSScriptRoot
Set-Location $root
$env:HF_HUB_OFFLINE = "1"
$seeds = "0 1 2 3 4 5 6 7 8 9"

function Run($name, $extra) {
    if (Test-Path "runs\$name.json") { Write-Output "[skip] $name"; return }
    Write-Output "[run ] $name  $(Get-Date -Format 'HH:mm:ss')"
    $cmd = "$py tools\finetune_cold.py --root datasets/OV/gc10_all --lr 0.0005 --repeats 10 --seeds $seeds --out runs\$name.json $extra"
    Invoke-Expression $cmd 2>&1 | Tee-Object -FilePath "runs\cross10_$name.log" | Out-Null
    Write-Output "[done] $name  $(Get-Date -Format 'HH:mm:ss')"
}

Run "cross10_ft_k3" "--ckpt runs\agn_neu_f0_s0\best.pt --shots 3 --iters 225"
Run "cross10_ft_k5" "--ckpt runs\agn_neu_f0_s0\best.pt --shots 5 --iters 375"
Run "cross10_scr_k3" "--from-scratch --shots 3 --iters 225"
Run "cross10_scr_k5" "--from-scratch --shots 5 --iters 375"
Write-Output "[ALL DONE] $(Get-Date -Format 'HH:mm:ss')"
