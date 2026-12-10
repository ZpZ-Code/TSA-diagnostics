"""阶段 1 评价：python stage1_eval.py → 源域条件预测.csv，并打印停止判据
每个（数据集, 窗口长, 模型 ∈ 零变化 / 线性 / 非线性）：
  样本      训练段 / 留出段窗口数；训练段 |d| > z_c 的样本数与比例
  技能      S = 1 − Σe² / Σd²（相对零变化预测）：全体、大变化子集 |d| > z_c、单视角放行批（a=1、κ=0 的批 × 通道上的窗口）
  稳健技能  1 − median|e| / median|d|（大变化子集）
  逐通道    大变化样本 ≥ 20 的通道上，S_big 的中位数
  源域单视角放行  a=1、κ=0 的批 × 通道数（训练段 / 留出段）
  耗时      源域状态序列、线性闭式解、非线性训练（秒）"""
import glob, os
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_17_condwit/pred'
B = 256


def skill(e, d):
    return float(1 - (e ** 2).sum() / max((d ** 2).sum(), 1e-12)) if d.numel() else np.nan


rows = []
for p in sorted(glob.glob(f'{PRED}/*.pt')):
    r = torch.load(p, weights_only=False)
    z = r['z'][None]; dv, dt = r['d_val'], r['d_train']
    big_v, big_t = dv.abs() > z, dt.abs() > z
    # 单视角放行：留出段批上 a=1、κ=0 的通道，取该批全部窗口
    pb = r['part_batch']; vb = np.where(pb == 'val')[0]
    sv = torch.zeros_like(dv, dtype=torch.bool)
    for j, b in enumerate(vb):
        msk = (r['a'][b] > 0) & ~r['kappa'][b]
        sv[j * B:(j + 1) * B, :] |= msk[None]
    sv = sv[:len(dv)]
    sv_tr = int(((r['a'][pb == 'train'] > 0) & ~r['kappa'][pb == 'train']).sum()); sv_va = int(((r['a'][pb == 'val'] > 0) & ~r['kappa'][pb == 'val']).sum())
    base = dict(数据集=r['ds'], 窗口长=r['L'], 通道数=r['C'], 训练窗口数=r['n_train'] // 1, 留出窗口数=r['n_val'], 训练段大变化样本=int(big_t.sum()),
                训练段大变化比例=float(big_t.float().mean()), 留出段大变化样本=int(big_v.sum()), 源域单视角放行_训练=sv_tr, 源域单视角放行_留出=sv_va,
                源域状态秒=r['t_seq'], 线性秒=r['t_lin'], 非线性训练秒=r['t_nn'])
    for name, e in (('零变化', dv.abs()), ('线性', r['e_val_lin']), ('非线性', r['e_val_nn'])):
        per_ch = [skill(e[:, c][big_v[:, c]], dv[:, c][big_v[:, c]]) for c in range(dv.shape[1]) if big_v[:, c].sum() >= 20]
        rows.append(dict(**base, 模型=name, 技能_全体=skill(e, dv), 技能_大变化=skill(e[big_v], dv[big_v]),
                         稳健技能_大变化=float(1 - e[big_v].median() / dv[big_v].abs().median()) if big_v.any() else np.nan,
                         技能_单视角放行批=skill(e[sv], dv[sv]) if sv.any() else np.nan,
                         逐通道技能中位_大变化=float(np.median(per_ch)) if per_ch else np.nan, 有效通道数=len(per_ch),
                         训练段技能_全体=skill(r[f'e_train_{ {"线性": "lin", "非线性": "nn"}[name]}'], dt) if name != '零变化' else 0.0))
D = pd.DataFrame(rows); D.to_csv(f'{HERE}/源域条件预测.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(D.round(4).to_string(index=False))
g = D[(D['窗口长'] == 10) & (D['模型'] == '非线性')]
ok = (g['训练段大变化样本'] >= 500) & (g['技能_大变化'] >= 0.2)
print('\n停止判据（窗口长 10，非线性）：'); print(g[['数据集', '训练段大变化样本', '技能_大变化']].assign(满足=ok.values).to_string(index=False))
print('满足的数据集数：', int(ok.sum()), '/ 5 →', '进入在线实验' if ok.sum() >= 3 else '停止')
