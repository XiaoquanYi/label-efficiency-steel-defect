# Stage 2: GC10 three-fold extension, waits for the NEU rebuild to finish. ASCII only.

$ErrorActionPreference = 'Stop'

$proj = $PSScriptRoot
$py = (Get-Command python).Source

Set-Location $proj
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if (-not (Test-Path -LiteralPath 'runs\gc10_stage')) { New-Item -ItemType Directory -Path 'runs\gc10_stage' -Force | Out-Null }

& $py 'tools/gc10_stage.py'
exit $LASTEXITCODE
