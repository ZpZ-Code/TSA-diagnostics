"""阶段一批次：python mkq.py → cp24_p1.txt
代表任务：五个公开集 × 四骨干，种子 0（GECCO、PUMP、SMD machine-1-1、PSM、SWaT，与以往 20 任务筛选相同）
压力测试（只用于理解投影行为）：MSL P-10、P-14；SMAP D-1、D-9、D-4 × 四骨干，种子 0"""
import os
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); PY = f'{T}/.venv/bin/python'
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EST = {'MLP': 2500, 'TIMESNET': 4000, 'PATCHTST': 3500, 'ITRANSFORMER': 3500}
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
TASKS = [(d, e) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'),
                             ('MSL', 'P-10'), ('MSL', 'P-14'), ('SMAP', 'D-1'), ('SMAP', 'D-9'), ('SMAP', 'D-4'))]
L = []
for d, e in TASKS:
    for bb in BBS:
        if os.path.isfile(f'{RUNS_DIR}/{d}/{bb}/seed0/{e}.json'):
            continue
        pre = f'{PY} {STRICT} {HERE}/cproj.py' if bb == 'TIMESNET' else f'{PY} {HERE}/cproj.py'
        L.append(f'{EST[bb]} cp24_{d}_{e}_{bb}_s0 {HERE} {pre} {d} {e} {bb} --seed 0')
L.sort(key=lambda s: 'TIMESNET' not in s)            # TimesNet 最慢，先发
open(f'{HERE}/cp24_p1.txt', 'w').write('\n'.join(L) + '\n'); print(len(L))
