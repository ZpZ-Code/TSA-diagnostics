"""评分授权解耦：汇总 逐任务数据.csv（20 个固定诊断任务，种子 0），打印报告用的表格。

  python summarize.py
"任务级胜格"：每个（任务, α, 指标）与同一实体、同一种子（0）四个基线中的最好值比较，主表口径
（窗口 AUPRC；点级 AUROC、VUS-PR、F1@α 用基准的 point_scores）。20 个任务 × 3 α × 4 指标 = 240 格。
它不等于主表（主表 SMD 是 28 台平均、三种子），只用于比较三组之间保留了多少相对基线的优势。"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
D = pd.read_csv(f'{HERE}/逐任务数据.csv')
D['alpha'] = D.alpha.astype(float)
MAP = {'主表_点AUROC': 'pt_AUC-ROC', '窗口AUPRC': 'win_AUPRC', '主表_点VUS-PR': 'pt_VUS-PR', '主表_点F1@α': 'pt_F1@alpha'}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

# 基线（同实体、种子 0）
B = []
for bb in D['骨干'].unique():
    b = pd.read_csv(f'{T}/results/summary/all_runs_long_{bb}.csv')
    b = b[(b.seed == 0) & b.method.isin(BASE)]
    for (ds, ent), g in D[D['骨干'] == bb].groupby(['数据集', '实体']):
        x = b[(b.ds == ds) & (b.entity == ent)]
        for al in (0.5, 1.0, 5.0):
            y = x[x.alpha.astype(float) == al]
            assert y.method.nunique() == 4, (bb, ds, ent, al)
            B.append(dict(数据集=ds, 实体=ent, 骨干=bb, alpha=al, **{k: y[v].max() for k, v in MAP.items()}))
B = pd.DataFrame(B).set_index(['数据集', '实体', '骨干', 'alpha'])
X = D.set_index(['数据集', '实体', '骨干', 'alpha'])
print('== 任务级胜格（20 个任务 × 3 α × 4 指标 = 240；主表口径，对同实体种子 0 的最佳基线）')
win = {}
for g in ('G0', 'G1', 'G2'):
    x = X[X['组'] == g]
    w = {k: int((x[k] > B[k].reindex(x.index)).sum()) for k in MAP}
    win[g] = w; print(f'  {g}：合计 {sum(w.values())}；' + '，'.join(f'{k.replace("主表_", "")} {v}' for k, v in w.items()))
for g in ('G1', 'G2'):
    a = (X[X['组'] == g][list(MAP)] > B.reindex(X[X['组'] == g].index)[list(MAP)])
    a0 = (X[X['组'] == 'G0'][list(MAP)] > B.reindex(X[X['组'] == 'G0'].index)[list(MAP)])
    print(f'  {g} 相对 G0：得 {int(((a == 1) & (a0 == 0)).values.sum())}，失 {int(((a == 0) & (a0 == 1)).values.sum())}')

print('\n== 排序指标（与阈值无关，20 个任务平均；α 无关，取 α=1 行）')
R = D[D.alpha == 1.0].groupby('组')[['窗口AUROC', '窗口AUPRC', '主表_点AUROC', '主表_点VUS-PR', '原生_点AUROC', '原生_点VUS-PR']].mean()
print(R.round(4).to_string())
print('\n== 按数据集 × 骨干：排序指标相对 G0 的变化（α=1 行）')
P = D[D.alpha == 1.0].pivot_table(index=['数据集', '骨干'], columns='组', values=['窗口AUPRC', '主表_点AUROC', '主表_点VUS-PR', '原生_点VUS-PR'])
for m in ['窗口AUPRC', '主表_点AUROC', '主表_点VUS-PR', '原生_点VUS-PR']:
    P[(m, 'G1-G0')] = P[(m, 'G1')] - P[(m, 'G0')]; P[(m, 'G2-G0')] = P[(m, 'G2')] - P[(m, 'G0')]
cols = [(m, d) for m in ['窗口AUPRC', '主表_点AUROC', '主表_点VUS-PR'] for d in ('G1-G0', 'G2-G0')]
print(P[cols].round(4).to_string())

print('\n== 阈值相关：F1@α 与窗口误报率 / 检出率（三个 α 分开，20 个任务平均）')
print(D.groupby(['组', 'alpha'])[['主表_点F1@α', '原生_点F1@α', '误报率', '检出率', '阈值']].mean().round(4).to_string())

print('\n== 评分授权变化与水平证据（α 无关，取 α=1 行；20 个任务平均）')
print(D[D.alpha == 1.0].groupby('组')[['授权变化比例', '由拒变豁免', '由豁免变拒', '水平项均值_正常', '水平项均值_异常', '水平项非零比例_正常', '水平项非零比例_异常']].mean().round(5).to_string())
print('\n== 按数据集：评分授权变化比例与水平证据（α=1 行，四骨干平均）')
print(D[D.alpha == 1.0].groupby(['数据集', '组'])[['授权变化比例', '水平项均值_正常', '水平项均值_异常', '水平项非零比例_正常', '水平项非零比例_异常', '误报率', '检出率']].mean().round(4).to_string())

print('\n== 点级聚合口径的影响：主表口径 − 原生口径（α=1 行，按组）')
for m in ('点AUROC', '点VUS-PR', '点F1@α'):
    d = (D[f'主表_{m}'] - D[f'原生_{m}'])[D.alpha == 1.0]
    print(f'  {m}：' + '，'.join(f'{g} {d[D.loc[d.index, "组"] == g].mean():+.4f}' for g in ('G0', 'G1', 'G2')))
