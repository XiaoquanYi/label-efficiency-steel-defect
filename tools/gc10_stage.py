# -*- coding: utf-8 -*-
"""第二阶段：GC10-DET 补到三折

依赖：先等第一阶段（NEU 五折重修）结束，避免抢占显存。
步骤：
  1) fold1 / fold2 训练类无关起点（train_ov.py，100 epoch）
  2) fold0/1/2 各跑 k=5、k=10 迁移，10 种子（640 / bs8）
"""
import json
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
MAIN_LOG = PROJ / 'runs' / 'rebuild' / 'run.log'
OUT_DIR = PROJ / 'runs' / 'gc10_stage'
LOG = OUT_DIR / 'stage.log'


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def wait_for_main(max_hours=20):
    """轮询主驱动日志，直到出现'全部结束'且之后 5 分钟无新增。"""
    t0 = time.time()
    seen_end = 0
    while True:
        if (time.time() - t0) / 3600 > max_hours:
            log('等待主驱动超过 %d 小时，直接开始' % max_hours)
            return
        if MAIN_LOG.exists():
            txt = MAIN_LOG.read_text(encoding='utf-8', errors='replace')
            lines = [ln for ln in txt.splitlines() if ln.strip()]
            if lines and '全部结束' in lines[-1]:
                seen_end += 1
                if seen_end >= 5:
                    log('主驱动已结束，开始 GC10 阶段')
                    return
            else:
                seen_end = 0
        time.sleep(60)


def run(cmd, name, timeout=21600):
    st = time.time()
    log('开始 %s' % name)
    try:
        p = subprocess.run(cmd, cwd=str(PROJ), capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=timeout)
        el = time.time() - st
        if p.returncode != 0:
            log('失败 %s rc=%d %.0fs %s' % (name, p.returncode, el, (p.stderr or '')[-400:]))
            return False
        tail = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()][-1:]
        log('完成 %s %.0fs %s' % (name, el, tail[0] if tail else ''))
        return True
    except subprocess.TimeoutExpired:
        log('超时 %s' % name)
        return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wait_for_main()

    # 1) 类无关起点
    for fold in (1, 2):
        ck = PROJ / 'runs' / ('agn_gc10_f%d_s0' % fold) / 'best.pt'
        if ck.exists():
            log('跳过起点 fold%d（已存在）' % fold)
            continue
        name = 'agn_gc10_f%d_s0' % fold
        cmd = [str(PY), 'train_ov.py',
               '--config', 'configs/ov_gc10.yaml',
               '--name', name,
               '--root', 'datasets/OV/gc10_fold%d' % fold,
               '--seed', '0']
        if not run(cmd, '起点 ' + name):
            log('起点失败，后续该折少样本不可用')

    # 2) 少样本 10 种子
    for fold in (0, 1, 2):
        ckpt = 'runs/agn_gc10_f%d_s0/best.pt' % fold
        if not (PROJ / ckpt).exists():
            log('缺起点 %s，跳过 fold%d' % (ckpt, fold))
            continue
        for shots in (5, 10):
            out = OUT_DIR / ('gc10_f%d_ft_k%d.json' % (fold, shots))
            if out.exists():
                try:
                    if json.loads(out.read_text(encoding='utf-8')).get('results'):
                        log('跳过 %s（已有结果）' % out.name)
                        continue
                except Exception:
                    pass
            cmd = [str(PY), 'tools/finetune_cold.py',
                   '--config', 'configs/agn_gc10.yaml',
                   '--root', 'datasets/OV/gc10_fold%d' % fold,
                   '--ckpt', ckpt,
                   '--shots', str(shots),
                   '--iters', str(75 * shots),
                   '--lr', '0.0005',
                   '--train-backbone',
                   '--repeats', '10',
                   '--seeds', *[str(i) for i in range(10)],
                   '--amp', '0',
                   '--bs', '8',
                   '--out', str(out)]
            run(cmd, out.name)

    log('GC10 阶段结束')


if __name__ == '__main__':
    sys.exit(main())
