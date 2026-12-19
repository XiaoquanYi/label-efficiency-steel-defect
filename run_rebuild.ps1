# Run the full rebuild batch (NEU 5 folds, multi-seed). ASCII only.

$ErrorActionPreference = 'Stop'

$proj = $PSScriptRoot
$py = (Get-Command python).Source
$driver = 'runs\rebuild\driver.log'

Set-Location $proj
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if (-not (Test-Path -LiteralPath 'runs\rebuild')) { New-Item -ItemType Directory -Path 'runs\rebuild' -Force | Out-Null }

Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

& $py 'tools/rebuild_all.py' --max-hours 14 2>&1 | Out-File -FilePath $driver -Append -Encoding utf8

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " rc=" + $LASTEXITCODE + " ====") -Encoding utf8
exit $LASTEXITCODE
