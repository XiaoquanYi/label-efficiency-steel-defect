# ============================================================
# 通宵总驱动：A（COCO 起点） → C（head-only k=20） → B（替代类别划分）
#
# 顺序理由：A 的结论可能直接改写论文主张（若 COCO 起点全面胜出，"17 张交叉点"
# 就要改写成"起点决定标注效率"），所以必须先跑、先看到；C 最便宜；B 需要重训
# 5 个底座，放在最后，跑不完也不影响前两组的产出。
#
# 每组脚本自带断点续跑（产物存在即跳过），中途崩了重跑本文件即可。
# 训练期间阻止系统待机，不改系统电源计划。
# ============================================================
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
Set-Location -LiteralPath $root

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class KeepAwake2 {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[KeepAwake2]::SetThreadExecutionState(0x80000000 -bor 0x00000001) | Out-Null

$master = 'runs\overnight.log'
function Log([string]$s) {
    Add-Content -Path $master -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] " + $s) -Encoding utf8
}

Log ("==== OVERNIGHT START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====")

Log "A 组：COCO 预训练起点对照 开始"
& pwsh -NoProfile -ExecutionPolicy Bypass -File "$root\run_exp_coco.ps1" *> 'runs\overnight_A.log'
Log "A 组 结束"

Log "C 组：head-only k=20 开始"
& pwsh -NoProfile -ExecutionPolicy Bypass -File "$root\run_headonly_k20.ps1" *> 'runs\overnight_C.log'
Log "C 组 结束"

Log "B 组：替代类别划分 开始"
& pwsh -NoProfile -ExecutionPolicy Bypass -File "$root\run_altproto.ps1" *> 'runs\overnight_B.log'
Log "B 组 结束"

Log ("==== OVERNIGHT END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====")


