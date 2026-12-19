# 等 B 组（替代划分）收尾后，自动接上 COCO 学习率复核，避免两张卡抢显存。
# 判断依据：altproto/driver.log 里出现 END 行。
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
Set-Location -LiteralPath $root

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class KeepAwake3 {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[KeepAwake3]::SetThreadExecutionState(0x80000000 -bor 0x00000001) | Out-Null

$chain = 'runs\chain.log'
Add-Content -Path $chain -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 等待 B 组结束") -Encoding utf8

$deadline = (Get-Date).AddHours(2)
while ((Get-Date) -lt $deadline) {
    $done = Select-String -Path 'runs\altproto\driver.log' -Pattern '==== END' -ErrorAction SilentlyContinue
    if ($done) { break }
    Start-Sleep -Seconds 30
}

Add-Content -Path $chain -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] B 组已结束，开始 lr 复核") -Encoding utf8
& pwsh -NoProfile -ExecutionPolicy Bypass -File "$root\run_coco_lr_probe.ps1" *> 'runs\chain_probe.log'
Add-Content -Path $chain -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] lr 复核结束") -Encoding utf8
