"""最终架构 B5_20_k1b 的验收批次：python mkfz.py
  fz_lock.txt  锁步（lockstep20.py）：主表 20 个筛选任务（GECCO、PUMP、SMD machine-1-1、PSM、SWaT × 四骨干，种子 0）
               + MSL P-15、SMAP T-3 × 四骨干（种子 0）+ 现场集 ClevelandCorral_v33 × MLP / TimesNet（种子 0）= 30
  fz_main.txt  正式运行 run.py --check：主表五集 384 + 现场集 v3.3 60 = 444（任务表与 Step 16/18/19 相同，tasks_main444.json）
  fz_ext.txt   正式运行 run.py --check：MSL / SMAP 有 B5_19_evid 导出的全部通道 × 骨干 × 三种子（四骨干公共通道 + 只有 MLP 能跑的短通道）
不按结果筛选骨干或实体：任务集合 = 已有导出的全集（短通道由 B5_14 校准的可行性决定，与结果无关）。"""
import json, os

T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
PY = f'{T}/.venv/bin/python'; V = f'{T}/baselines/A1/B5_20_k1b'
STRICT = f'{T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone'
EV = f'{T}/results/A1/B5_19_evid'
EST = {'MLP': 2500, 'TIMESNET': 4000, 'PATCHTST': 3500, 'ITRANSFORMER': 3500}


def line(name, cwd, script, ds, ent, bb, seed, perch=None):
    env = f'env {perch} ' if perch else ''
    pre = f'{PY} {STRICT} {script}' if bb == 'TIMESNET' else f'{PY} {script}'
    args = f'{ds} {ent} {bb} --seed {seed}' if script.endswith('lockstep20.py') else f'--ds {ds} --entity {ent} --backbone {bb} --seed {seed} --check'
    return f'{EST[bb]} {name} {cwd} {env}{pre} {args}'


tasks = json.load(open(f'{HERE}/tasks_main444.json'))
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
lock = [(d, e, bb, 0, None) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'),
                                          ('MSL', 'P-15'), ('SMAP', 'T-3')) for bb in BBS]
lock += [t for t in map(tuple, tasks) if t[0] == 'ClevelandCorral_v33' and t[3] == 0 and t[2] in ('MLP', 'TIMESNET')]
L = [line(f'fzl_{d}_{e}_{bb}_s{s}', HERE, f'{HERE}/lockstep20.py', d, e, bb, s, p) for d, e, bb, s, p in lock]
Mn = [line(f'fz_{d}_{e}_{bb}_s{s}', V, 'run.py', d, e, bb, s, p) for d, e, bb, s, p in map(tuple, tasks)]
ext = []
for ds in ('MSL', 'SMAP'):
    for bb in BBS:
        for s in (0, 1, 2):
            d = f'{EV}/{ds}/{bb}/seed{s}'
            for ent in sorted(os.listdir(d)):
                if ent != ds and os.path.isfile(f'{d}/{ent}/export.npz'):
                    ext.append((ds, ent, bb, s))
X = [line(f'fz_{d}_{e}_{bb}_s{s}', V, 'run.py', d, e, bb, s) for d, e, bb, s in ext]
for nm, ls in (('fz_lock', L), ('fz_main', Mn), ('fz_ext', X)):
    open(f'{HERE}/{nm}.txt', 'w').write('\n'.join(ls) + '\n')
    print(nm, len(ls))
