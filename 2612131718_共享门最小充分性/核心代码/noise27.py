"""Step 27 噪声底线：python noise27.py > <报告目录>/噪声底线.txt
ORIG 重跑 与 冻结 B5_20 已有结果（Step 24 C1，同一冻结轨道的另一次 GPU 运行）之间、以及 OR 与 ORIG 之间，
逐窗口 S 相对差 > 1e−4 的窗口比例与相对差中位数，用来区分"共享门造成的分化"与"GPU 浮点非确定性"。"""
import numpy as np, pandas as pd
T = '/data/datasets/zpz/warehouse/TSA'; OUT = f'{T}/results/A1/B5_22_orgate'; S24 = f'{T}/results/A1/Step24_cproj/runs'
rows = []
for ds, ent in (('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')):
    for bb in ('MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER'):
        fz = np.load(f'{S24}/{ds}/{bb}/seed0/{ent}.npz')['test_C1'].astype(np.float64)
        o = np.load(f'{OUT}/ORIG/{ds}/{bb}/seed0/{ent}.npz')['test_S'].astype(np.float64)
        x = np.load(f'{OUT}/OR/{ds}/{bb}/seed0/{ent}.npz')['test_S'].astype(np.float64)
        r = {}
        for nm, a, b in (('噪声_ORIG重跑vs冻结', o, fz), ('OR_vs_ORIG', x, o)):
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
            r[f'{nm}_不同窗口比例'] = float((rel > 1e-4).mean()); r[f'{nm}_相对差中位'] = float(np.median(rel)); r[f'{nm}_相对差99分位'] = float(np.quantile(rel, 0.99))
        rows.append(dict(集=ds, 骨干=bb, **r))
D = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(D.set_index(['集', '骨干']).to_string(float_format=lambda v: f'{v:.3g}'))
print('-- 按骨干平均'); print(D.groupby('骨干').mean(numeric_only=True).to_string(float_format=lambda v: f'{v:.3g}'))
