"""Step 27 批次：python mkq.py → or27.txt（20 个代表任务 × ORIG / OR，种子 0；已有结果的跳过）"""
import os
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); PY = f'{T}/.venv/bin/python'
OUT = f'{T}/results/A1/B5_22_orgate'
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EST = {'MLP': 1500, 'TIMESNET': 2800, 'PATCHTST': 1500, 'ITRANSFORMER': 1500}
TASKS = [('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')]
L = []
for m in ('ORIG', 'OR'):
    for d, e in TASKS:
        for bb in EST:
            if os.path.isfile(f'{OUT}/{m}/{d}/{bb}/seed0/{e}.json'):
                continue
            pre = f'{PY} {STRICT} {HERE}/run_or.py' if bb == 'TIMESNET' else f'{PY} {HERE}/run_or.py'
            L.append(f'{EST[bb]} or27_{m}_{d}_{bb}_s0 {HERE} {pre} {d} {e} {bb} --mode {m} --seed 0')
L.sort(key=lambda s: 'TIMESNET' not in s)
open(f'{HERE}/or27.txt', 'w').write('\n'.join(L) + '\n'); print(len(L))
