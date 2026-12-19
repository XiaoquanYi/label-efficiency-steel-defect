# -*- coding: utf-8 -*-
"""全量重修驱动：NEU 五折多种子批处理

配比（每折）：
  迁移  k=5/10/20 各 10 种子，k=50 各 5 种子   -> 35 次
  从零  k=5/10/20/50 各 5 种子                 -> 20 次
合计 55 次/折 × 5 折 = 275 次。

每个任务一个 json，落在 runs/rebuild/ 下；已存在且可解析的任务默认跳过。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
OUT_DIR = PROJ / 'runs' / 'rebuild'
LOG = OUT_DIR / 'run.log'

FT_PLAN = [(5, 10), (10, 10), (20, 10), (50, 5)]
SCRATCH_PLAN = [(5, 5), (10, 5), (20, 5), (50, 5)]
ITERS_PER_SHOT = 75
LR = '0.0005'
BS = '8'


def log(msg):
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    line = '[%s] %s' % (stamp, msg)
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_tasks(folds):
    tasks = []
    for fold in folds:
        ck = 'runs/agn_neu_f%d_s0/best.pt' % fold
        for shots, nseed in FT_PLAN:
            tasks.append(dict(
                name='neu_f%d_ft_k%d' % (fold, shots),
                fold=fold, shots=shots, iters=ITERS_PER_SHOT * shots,
                mode='ft', seeds=list(range(nseed)), ckpt=ck,
            ))
        for shots, nseed in SCRATCH_PLAN:
            tasks.append(dict(
                name='neu_f%d_scratch_k%d' % (fold, shots),
                fold=fold, shots=shots, iters=ITERS_PER_SHOT * shots,
                mode='scratch', seeds=list(range(nseed)), ckpt=None,
            ))
    return tasks


def build_cmd(t, out_path):
    cmd = [
        str(PY), 'tools/finetune_cold.py',
        '--config', 'configs/agn_neu.yaml',
        '--root', 'datasets/OV/neu_fold%d' % t['fold'],
        '--shots', str(t['shots']),
        '--iters', str(t['iters']),
        '--lr', LR,
        '--train-backbone',
        '--repeats', str(len(t['seeds'])),
        '--seeds', *[str(s) for s in t['seeds']],
        '--amp', '0',
        '--bs', BS,
        '--out', str(out_path),
    ]
    if t['mode'] == 'ft':
        if not (PROJ / t['ckpt']).exists():
            raise FileNotFoundError(t['ckpt'])
        cmd += ['--ckpt', t['ckpt']]
    else:
        cmd += ['--from-scratch']
    return cmd


def done_ok(path):
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        return bool(d.get('results'))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='*', default=[0, 1, 2, 3, 4])
    ap.add_argument('--only', default=None, help='只跑名称包含该子串的任务')
    ap.add_argument('--max-hours', type=float, default=0, help='超过时长后不再启动新任务，0 表示不限')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--redo', action='store_true', help='忽略已有结果，全部重跑')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args.folds)
    if args.only:
        tasks = [t for t in tasks if args.only in t['name']]
    total = len(tasks)
    log('任务总数 %d（折 %s）' % (total, ','.join(str(f) for f in args.folds)))

    t0 = time.time()
    run = 0
    for i, t in enumerate(tasks, 1):
        out_path = OUT_DIR / ('%s.json' % t['name'])
        if not args.redo and done_ok(out_path):
            log('[%d/%d] 跳过 %s（已有结果）' % (i, total, t['name']))
            continue
        if args.max_hours and (time.time() - t0) / 3600 > args.max_hours:
            log('达到时长上限 %.1f h，停止启动新任务' % args.max_hours)
            break
        cmd = build_cmd(t, out_path)
        if args.dry_run:
            log('[dry] ' + ' '.join(cmd))
            continue
        run += 1
        log('[%d/%d] 开始 %s  shots=%d iters=%d seeds=%d' % (
            i, total, t['name'], t['shots'], t['iters'], len(t['seeds'])))
        st = time.time()
        try:
            p = subprocess.run(cmd, cwd=str(PROJ), capture_output=True,
                               text=True, encoding='utf-8', errors='replace',
                               timeout=14400)
            elapsed = time.time() - st
            tail = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()][-2:]
            if p.returncode != 0:
                log('失败 %s rc=%d 用时 %.0fs  stderr=%s' % (
                    t['name'], p.returncode, elapsed, (p.stderr or '')[-400:]))
                continue
            summary = tail[-1] if tail else ''
            log('完成 %s 用时 %.0fs  %s' % (t['name'], elapsed, summary))
        except subprocess.TimeoutExpired:
            log('超时 %s（>4h）' % t['name'])
        except Exception as e:
            log('异常 %s: %s' % (t['name'], e))

    log('全部结束：本次实际执行 %d 个任务，总耗时 %.1f 分钟' % (run, (time.time() - t0) / 60))


if __name__ == '__main__':
    sys.exit(main())
