"""Step 28 批次：python mkq.py controlled → rccr_ctrl.txt（5 个任务）；python mkq.py online → rccr_on.txt（20 个代表任务）"""
import os, sys
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); PY = f'{T}/.venv/bin/python'
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EST = {'MLP': 2000, 'TIMESNET': 3000, 'PATCHTST': 2500, 'ITRANSFORMER': 2500}
what = sys.argv[1]
if what == 'controlled':
    tasks = [('GECCO', 'GECCO', 'MLP'), ('PSM', 'PSM', 'TIMESNET'), ('PUMP', 'PUMP', 'PATCHTST'), ('SWaT', 'SWaT', 'ITRANSFORMER'), ('SMD', 'machine-1-1', 'MLP')]
else:
    tasks = [(d, e, bb) for d, e in (('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')) for bb in EST]
L = []
for d, e, bb in tasks:
    pre = f'{PY} {STRICT} {HERE}/rccr.py' if bb == 'TIMESNET' else f'{PY} {HERE}/rccr.py'
    L.append(f'{EST[bb]} rccr_{what[:4]}_{d}_{bb}_s0 {HERE} {pre} {d} {e} {bb} --{what} --seed 0')
L.sort(key=lambda s: 'TIMESNET' not in s)
nm = f'rccr_{what[:4]}'; open(f'{HERE}/{nm}.txt', 'w').write('\n'.join(L) + '\n'); print(nm, len(L))
