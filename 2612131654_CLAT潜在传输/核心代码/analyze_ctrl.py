"""Step 26 第 7 节汇总：python analyze_ctrl.py > <报告目录>/受控验证.txt
事先写定的判定线（20 个任务中至少 15 个满足，否则视为"明显不能执行基本推断"，停止，不跑公开集）：
  a 水平跟随：S1 的 L1 d_end / 3 ∈ [0.5, 1.5]
  b 振幅跟随：S2 的 L1 s_end_ratio（原始单位 s / log 2）∈ [0.5, 1.5]
  c 私有异常：S4 的 L1 结构扰动窗口 AUROC ≥ 0.7
  d 共存：S5 的 L1 同时满足 a 与 c
另报：S3 联合迁移的两项跟随、迁移吸收（最后 4 批分数 / 基线）、骨干响应建模的影响（L1 vs L1naive）、L0 对照、源域响应诊断。"""
import glob, json, sys

import numpy as np, pandas as pd

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B7_0_clat/controlled'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)
rows, src = [], []
for f in sorted(glob.glob(f'{OUT}/*/*/seed0/*.json')):
    z = json.load(open(f)); base = dict(集=z['ds'], 骨干=z['backbone'])
    for k, r in z['results'].items():
        sc, var = k.split('_', 1)
        rows.append(dict(base, 场景=sc, 变体=var, d_end=r['d_end'], s_ratio=r['s_end_ratio'], AUROC=r['struct_auroc'],
                         后验_扰动=r['post_struct'], 后验_其他=r['post_other'], 起点分数比=r.get('S_ratio_onset'), 后期分数比=r.get('S_ratio_late'),
                         pD0_after=r['pD_after'][0], pDdrift_after=sum(r['pD_after'][1:]), s截断=r['s_clip']))
    d = z['source_diag']
    for k in ('L', 'A'):
        B = np.array(d[f'resp_{k}_B']); R2 = np.array(d[f'resp_{k}_R2']); X = np.array(d[f'resp_{k}_cross_ratio'])
        src.append(dict(base, 干预=k, **{f'B_{n}': float(np.median(B[:, i])) for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])},
                        **{f'R2_{n}': float(np.median(R2[:, i])) for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])},
                        **{f'跨通道比_{n}': float(np.median(X[:, i])) for i, n in enumerate(['q̄', 'r_c'], start=0) for i in [i + 2]}))
    vr = d['val_response']
    for kk, v in vr.items():
        src.append(dict(base, 干预=f'验证{kk}', **{f'相对误差_{n}': v['rel_err'][i] for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])},
                        **{f'实际Δ_{n}': v['mean_du'][i] for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])}, **{f'预测Δ_{n}': v['mean_pred'][i] for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])}))
    src[-1]['_checks'] = json.dumps(z['checks'])
R = pd.DataFrame(rows); Sd = pd.DataFrame(src)
print('任务数', R[['集', '骨干']].drop_duplicates().shape[0])

g = lambda sc, var: R[(R['场景'] == sc) & (R['变体'] == var)].set_index(['集', '骨干'])
a = g('S1', 'L1')['d_end'] / 3; b = g('S2', 'L1')['s_ratio']; c = g('S4', 'L1')['AUROC']; d5 = g('S5', 'L1')
ok_a = a.between(0.5, 1.5); ok_b = b.between(0.5, 1.5); ok_c = c >= 0.7; ok_d = (d5['d_end'] / 3).between(0.5, 1.5) & (d5['AUROC'] >= 0.7)
print('\n#### 事先判定线（L1；20 个任务中至少 15 个）')
print(f'  a 水平跟随 d_end/3 ∈ [0.5,1.5]：{int(ok_a.sum())}/20')
print(f'  b 振幅跟随 s/log2 ∈ [0.5,1.5]：{int(ok_b.sum())}/20')
print(f'  c 结构扰动 AUROC ≥ 0.7：{int(ok_c.sum())}/20')
print(f'  d 共存（S5 同时满足 a、c）：{int(ok_d.sum())}/20')
print(pd.DataFrame({'a_d/3': a, 'b_s/log2': b, 'c_AUROC': c, 'd_S5_d/3': d5['d_end'] / 3, 'd_S5_AUROC': d5['AUROC']}).round(3).to_string())

print('\n#### 各场景 × 变体（20 个任务的中位数）')
print(R.groupby(['场景', '变体'])[['d_end', 's_ratio', 'AUROC', '后验_扰动', '后验_其他', '起点分数比', '后期分数比', 'pD0_after', 'pDdrift_after', 's截断']].median().round(3).to_string())
print('\n#### S3 联合迁移（L1）：两项跟随')
s3 = g('S3', 'L1'); print(pd.DataFrame({'d/3': s3['d_end'] / 3, 's/log2': s3['s_ratio'], '后期分数比': s3['后期分数比']}).round(3).to_string())
print('\n#### 骨干响应建模的影响：L1 vs L1naive（B_L = e_w、B_A = e_ℓ）')
for sc in ('S1', 'S3', 'S5'):
    x, y = g(sc, 'L1'), g(sc, 'L1naive')
    print(f'  {sc}: d/3 中位 L1 {np.median(x["d_end"] / 3):.3f} vs naive {np.median(y["d_end"] / 3):.3f}；s/log2 中位 {np.median(x["s_ratio"]):.3f} vs {np.median(y["s_ratio"]):.3f}；'
          f'后期分数比中位 {np.median(x["后期分数比"]):.3f} vs {np.median(y["后期分数比"]):.3f}；AUROC 中位 {np.median(x["AUROC"]):.3f} vs {np.median(y["AUROC"]):.3f}')
print('\n#### L0 对照（同场景）：d/3、s/log2、AUROC 中位')
for sc in ('S1', 'S2', 'S3', 'S4', 'S5'):
    x, y = g(sc, 'L1'), g(sc, 'L0')
    print(f'  {sc}: L1 {np.median(x["d_end"] / 3):.3f} / {np.median(x["s_ratio"]):.3f} / {np.median(x["AUROC"]):.3f}   L0 {np.median(y["d_end"] / 3):.3f} / {np.median(y["s_ratio"]):.3f} / {np.median(y["AUROC"]):.3f}')

print('\n#### 源域骨干响应（训练段 δ = ±1，逐通道独立随机符号；通道中位数）')
cols = [c for c in Sd.columns if c.startswith(('B_', 'R2_', '跨通道比_'))]
print(Sd[Sd['干预'].isin(['L', 'A'])].set_index(['干预', '骨干', '集'])[cols].sort_index().round(3).to_string())
print('-- 按骨干平均')
print(Sd[Sd['干预'].isin(['L', 'A'])].groupby(['干预', '骨干'])[cols].mean().round(3).to_string())
print('\n#### 验证段线性响应核验（δ ∈ {−2, −0.5, 0.5, 2}，全部通道同一 δ；按骨干平均）')
vc = [c for c in Sd.columns if c.startswith(('相对误差_', '实际Δ_', '预测Δ_'))]
V = Sd[Sd['干预'].str.startswith('验证')].copy()
print(V.groupby(['干预', '骨干'])[vc].mean().round(3).to_string())
print('\n#### 实现核验（受控运行）')
for f in sorted(glob.glob(f'{OUT}/*/*/seed0/*.json')):
    z = json.load(open(f)); print(' ', z['ds'], z['backbone'], z['checks'])
