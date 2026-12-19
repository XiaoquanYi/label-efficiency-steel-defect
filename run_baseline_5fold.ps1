# YOLO-World 5-fold baseline (fold1..4; fold0 already done)
$py = (Get-Command python).Source
$work = $PSScriptRoot
Set-Location -LiteralPath $work
New-Item -ItemType Directory -Force -Path 'runs\baselines\5fold' | Out-Null

foreach ($f in 1..4) {
    foreach ($style in @('full', 'name')) {
        $out = "runs\baselines\5fold\yw_${style}_f$f.json"
        if (-not (Test-Path $out)) {
            Write-Output "=== yolo-world $style fold$f ==="
            & $py baselines\eval_yolo_world.py --root "datasets\OV\neu_fold$f" --split test_unseen --profile neu --prompt-style $style --conf 0.001 --out $out *> "runs\baselines\5fold\yw_${style}_f$f.log"
        }
    }
}
Write-Output "YW_5FOLD_DONE"
