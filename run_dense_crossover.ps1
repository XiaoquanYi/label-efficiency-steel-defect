# 交叉点加密采样：k = 12 / 14 / 16 / 18，五折 x 10 种子，其余与主实验完全一致
# （iters = 75 x k, lr 5e-4, bs 8, --train-backbone, 同起点 ckpt、同支持集划分 rng）。
# 目的：把交叉点从 10-20 之间的线性插值变成逐点实测，并给出交叉点自身的折间不确定度。
#
# 可断点续跑：已存在的 json 跳过。
# 训练期间阻止系统待机（只在脚本存活期间生效，不改系统电源计划）。

$ErrorActionPreference = 'Continue'
$py = (Get-Command python).Source
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'runs\dense' | Out-Null

# 阻止待机：ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class KeepAwake {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[KeepAwake]::SetThreadExecutionState(0x80000000 -bor 0x00000001) | Out-Null

$driver = 'runs\dense\driver.log'
Add-Content -Path $driver -Value ("==== START " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8

foreach ($k in 12, 14, 16, 18) {
    $iters = 75 * $k
    foreach ($f in 0..4) {
        $root = "datasets\OV\neu_fold$f"
        $ck = "runs\agn_neu_f${f}_s0\best.pt"
        $out = "runs\dense\dense_f${f}_k${k}.json"
        $log = "runs\dense\dense_f${f}_k${k}.log"
        if (Test-Path -LiteralPath $out) {
            Add-Content -Path $driver -Value ("[skip] k=$k fold $f 已存在") -Encoding utf8
            continue
        }
        $t0 = Get-Date
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 开始 k=$k fold $f iters=$iters") -Encoding utf8
        & $py tools\finetune_cold.py --config configs\agn_neu.yaml --root $root --shots $k --iters $iters `
            --lr 0.0005 --repeats 10 --seeds 0 1 2 3 4 5 6 7 8 9 --amp 0 --bs 8 --train-backbone `
            --ckpt $ck --out $out *> $log
        $dt = [int]((Get-Date) - $t0).TotalSeconds
        Add-Content -Path $driver -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] 完成 k=$k fold $f 用时 ${dt}s") -Encoding utf8
    }
}

Add-Content -Path $driver -Value ("==== END " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " ====") -Encoding utf8
