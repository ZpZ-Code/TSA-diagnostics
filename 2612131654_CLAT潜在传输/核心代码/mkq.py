"""Step 26 批次：python mkq.py controlled → clat_ctrl.txt（20 个代表任务的受控机制验证）；python mkq.py online → clat_on.txt（L0、L1 × 20）"""
import os, sys
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); PY = f'{T}/.venv/bin/python'
OUT = f'{T}/results/A1/B7_0_clat'
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EST = {'MLP': 1500, 'TIMESNET': 2800, 'PATCHTST': 1500, 'ITRANSFORMER': 1500}
TASKS = [('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')]
what = sys.argv[1]; L = []
for d, e in TASKS:
    for bb in EST:
        pre = f'{PY} {STRICT} {HERE}/clat.py' if bb == 'TIMESNET' else f'{PY} {HERE}/clat.py'
        if what == 'controlled':
            L.append(f'{EST[bb]} clatc_{d}_{bb}_s0 {HERE} {pre} {d} {e} {bb} --controlled --seed 0')
        else:
            for br in ('L1', 'L0'):
                if not os.path.isfile(f'{OUT}/{br}/{d}/{bb}/seed0/{e}.json'):
                    L.append(f'{EST[bb]} clat_{br}_{d}_{bb}_s0 {HERE} {pre} {d} {e} {bb} --branch {br} --seed 0')
L.sort(key=lambda s: 'TIMESNET' not in s)
nm = 'clat_ctrl' if what == 'controlled' else 'clat_on'
open(f'{HERE}/{nm}.txt', 'w').write('\n'.join(L) + '\n'); print(nm, len(L))
