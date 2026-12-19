# GC10 fold0 class-agnostic start detector, 100 epochs, resumable.
# Launched via Windows Task Scheduler with an S4U principal so the process does
# NOT die when the interactive Windows session disconnects (device switching).
# ASCII only.

$ErrorActionPreference = 'Stop'
$env:PYTHONUNBUFFERED = '1'

$proj = $PSScriptRoot
$py   = (Get-Command python).Source
$run  = Join-Path $proj 'runs\agn_gc10_f0_s0'
$last = Join-Path $run 'last.pt'

Set-Location -LiteralPath $proj
New-Item -ItemType Directory -Force -Path $run | Out-Null

$pyArgs = @(
    'train_ov.py',
    '--config', 'configs\agn_gc10.yaml',
    '--name', 'agn_gc10_f0_s0',
    '--root', 'datasets/OV/gc10_fold0',
    '--epochs', '100'
)
if (Test-Path -LiteralPath $last) {
    $pyArgs += @('--resume', 'runs\agn_gc10_f0_s0\last.pt')
}

# append so a resumed run keeps one continuous log
& $py @pyArgs *>> (Join-Path $run 'train.out')

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath (Join-Path $run 'train.done') -Encoding utf8 -Append
