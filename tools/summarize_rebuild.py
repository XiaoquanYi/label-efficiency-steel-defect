# -*- coding: utf-8 -*-
"""汇总重修结果：跨折统计、配对检验、交叉点、GC10 三折"""
import glob
import json
import re
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / 'runs' / 'rebuild' / 'summary.md'
BASELINE = 18.89  # 最强零样本基线 YOLO-World-name

OLD = {
    'ft': {5: (5.45, 1.99), 10: (10.88, 2.55), 20: (24.32, 3.28), 50: (38.42, 5.26)},
    'scratch': {5: (1.29, 0.62), 10: (1.88, 0.74), 20: (6.11, 1.71), 50: (19.68, 3.01)},
}


def load_neu():
    cells = {}
    for f in glob.glob(str(PROJ / 'runs' / 'rebuild' / '*.json')):
        m = re.search(r'neu_f(\d)_(ft|scratch)_k(\d+)', f)
        if not m:
            continue
        fold, mode, k = int(m.group(1)), m.group(2), int(m.group(3))
        d = json.loads(Path(f).read_text(encoding='utf-8'))['results']
        for _, v in d.items():
            cells[(mode, fold, k)] = np.array(v['per_seed']) * 100
    return cells


def p_two_sided(t, df):
    """Student t 双尾 p，仅支持整数 df<=2 的解析式，其余用正态近似兜底。"""
    tt = abs(t)
    if df == 1:
        return 1 - (2 / np.pi) * np.arctan(tt)
    if df == 2:
        return 1 - tt / np.sqrt(2 + tt * tt)
    # 正态近似
    from math import erf, sqrt
    return 2 * (1 - 0.5 * (1 + erf(tt / sqrt(2))))


def main():
    cells = load_neu()
    folds = sorted({f for (_, f, _) in cells})
    lines = ['# 重修结果汇总', '']
    lines.append('自动生成，数据源 runs/rebuild/*.json，零样本最强基线 %.2f' % BASELINE)
    lines.append('')

    stats = {}
    for mode in ('ft', 'scratch'):
        lines.append('## %s' % ('迁移（微调）' if mode == 'ft' else '从零训练'))
        lines.append('')
        lines.append('| k | ' + ' | '.join('fold%d' % f for f in folds) + ' | 跨折均值±sd | 旧表 |')
        lines.append('|---|' + '---|' * len(folds) + '---|---|')
        for k in (5, 10, 20, 50):
            row = []
            fold_means = []
            for f in folds:
                arr = cells.get((mode, f, k))
                if arr is None:
                    row.append('—')
                else:
                    row.append('%.2f' % arr.mean())
                    fold_means.append(arr.mean())
            fm = np.array(fold_means)
            stats[(mode, k)] = (fm.mean(), fm.std(ddof=1) if len(fm) > 1 else 0.0,
                                fm, len(fm))
            old = OLD[mode][k]
            lines.append('| %d | %s | %.2f ± %.2f | %.2f ± %.2f |' % (
                k, ' | '.join(row), fm.mean(),
                fm.std(ddof=1) if len(fm) > 1 else 0.0, old[0], old[1]))
        lines.append('')

    lines.append('## 配对检验（迁移 vs 从零，同折配对）')
    lines.append('')
    lines.append('| k | 迁移均值 | 从零均值 | 差值 | t (df=%d) | p |' % (len(folds) - 1))
    lines.append('|---|---|---|---|---|---|')
    for k in (5, 10, 20, 50):
        a = stats[('ft', k)][2]
        b = stats[('scratch', k)][2]
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        m = d.mean()
        s = d.std(ddof=1)
        t = m / (s / np.sqrt(n))
        lines.append('| %d | %.2f | %.2f | %+.2f | %.2f | %.4f |' % (
            k, a[:n].mean(), b[:n].mean(), m, t, p_two_sided(t, n - 1)))
    lines.append('')

    m10 = stats[('ft', 10)][0]
    m20 = stats[('ft', 20)][0]
    frac = (BASELINE - m10) / (m20 - m10)
    cross = 10 + 10 * frac
    lines.append('## 交叉点')
    lines.append('')
    lines.append('k=10 均值 %.2f，k=20 均值 %.2f，插值到 %.2f 得 **%.1f 张/类**（原文写 16）。' % (
        m10, m20, BASELINE, cross))
    lines.append('')

    # GC10
    gdir = PROJ / 'runs' / 'gc10_stage'
    if gdir.exists():
        lines.append('## GC10-DET 三折')
        lines.append('')
        lines.append('| fold | k=5 | k=10 |')
        lines.append('|---|---|---|')
        g = {}
        for f in sorted(gdir.glob('*.json')):
            mm = re.search(r'gc10_f(\d)_ft_k(\d+)', f.name)
            if not mm:
                continue
            fold, k = int(mm.group(1)), int(mm.group(2))
            d = json.loads(f.read_text(encoding='utf-8'))['results']
            for _, v in d.items():
                arr = np.array(v['per_seed']) * 100
                g[(fold, k)] = arr
        for fold in sorted({f for (f, _) in g}):
            a = g.get((fold, 5))
            b = g.get((fold, 10))
            lines.append('| %d | %s | %s |' % (
                fold,
                '%.2f ± %.2f' % (a.mean(), a.std(ddof=1)) if a is not None else '—',
                '%.2f ± %.2f' % (b.mean(), b.std(ddof=1)) if b is not None else '—'))
        lines.append('')
        for k in (5, 10):
            vals = [g[(f, k)].mean() for f in sorted({f for (f, _) in g}) if (f, k) in g]
            if vals:
                lines.append('k=%d 三折均值 %.2f（sd %.2f）' % (k, np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0))
        lines.append('')

    OUT.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print('\n[saved] %s' % OUT)


if __name__ == '__main__':
    main()
