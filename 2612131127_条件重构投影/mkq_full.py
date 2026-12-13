"""全量验证批次（阶段一判定通过后）：python mkq_full.py → cp24_full.txt
  主表五集 384 + 现场 v3.3 60（任务表与 Step 16/18/19/20 相同：tasks_main444.json）
  + MSL/SMAP：有 B5_19_evid 导出的全部通道 × 骨干 × 三种子（与 B5_20 验收相同），其中骨干检查点不在本机的（122 个 TimesNet，在 A3）跳过并列出
已有结果（阶段一）的任务跳过。"""
import json, os
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); PY = f'{T}/.venv/bin/python'
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EST = {'MLP': 2500, 'TIMESNET': 4000, 'PATCHTST': 3500, 'ITRANSFORMER': 3500}; BBS = list(EST)
EV = f'{T}/results/A1/B5_19_evid'; BK = f'{T}/results/_backbones'
tasks = [tuple(x) for x in json.load(open(f'{HERE}/tasks_main444.json'))]
for ds in ('MSL', 'SMAP'):
    for bb in BBS:
        for s in (0, 1, 2):
            d = f'{EV}/{ds}/{bb}/seed{s}'
            tasks += [(ds, e, bb, s, None) for e in sorted(os.listdir(d)) if e != ds and os.path.isfile(f'{d}/{e}/export.npz')]
L, skip, a3 = [], 0, []
for d, e, bb, s, perch in tasks:
    if os.path.isfile(f'{RUNS_DIR}/{d}/{bb}/seed{s}/{e}.json'):
        skip += 1; continue
    if d in ('MSL', 'SMAP') and not os.path.isfile(f'{BK}/{d}/{bb}/seed{s}/{e}/checkpoint_best.pth'):
        a3.append(f'{d} {e} {bb} {s}'); continue
    env = f'env {perch} ' if perch else ''
    pre = f'{PY} {STRICT} {HERE}/cproj.py' if bb == 'TIMESNET' else f'{PY} {HERE}/cproj.py'
    L.append(f'{EST[bb]} cp24f_{d}_{e}_{bb}_s{s} {HERE} {env}{pre} {d} {e} {bb} --seed {s}')
L.sort(key=lambda x: 'TIMESNET' not in x)
open(f'{HERE}/cp24_full.txt', 'w').write('\n'.join(L) + '\n'); open(f'{HERE}/待A3任务.txt', 'w').write('\n'.join(a3) + '\n')
print('任务', len(tasks), '已有', skip, '本机提交', len(L), '需 A3', len(a3))
