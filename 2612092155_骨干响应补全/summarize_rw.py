"""Step 8 汇总：python summarize_rw.py > summary.txt"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); G = pd.read_csv(f'{HERE}/响应矩阵.csv'); EV = pd.read_csv(f'{HERE}/逐任务特征值.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
BR = ['P0', 'P1', 'P2', 'P3', 'P4']; a1 = M[M.alpha == 1.0]

print('== 核对')
print(a1[a1['分支'] == 'P1'][['数据集', '骨干', 'P1与在线分数最大相对差', '在线分数与Step5最大相对差', 'q平方与原水平证据最大绝对差_运行内']].to_string(index=False))

print('\n== 响应矩阵 G（δ=0.25）与 W')
c = ['数据集', '骨干', 'C', 'G对角均值', 'G特征值最大', 'G特征值中位', 'G特征值最小', '特征值不小于1比例', '特征值不大于0点05比例', '有效秩_参与率', 'G非对角能量占比',
     '跨通道输出能量占比', 'W对角均值', 'W对角最小', 'W对角最大', 'W与I差_F除以根号C', 'W非对角能量占比']
print(G[c].round(3).to_string(index=False))
print('\n== 稳定性与开销')
print(G[['数据集', '骨干', 'δ稳定性_G相对差', 'δ稳定性_W相对差', '两半稳定性_W相对差', '计时_响应矩阵秒', '计时_五分支评分秒', '每窗额外乘法数_P4']].round(4).to_string(index=False))
print('\n== 在线状态（测试流 25/50/75%）：适配后路径的 G 最大特征值与 W 相对差')
oc = [k for k in G.columns if k.startswith('在线') and ('特征值最大' in k or 'W相对差' in k)]
print(G[['数据集', '骨干'] + oc].round(3).to_string(index=False))

mc = ['点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%']
print('\n== 20 任务平均 / 中位数（α 无关）')
print(a1.groupby('分支')[mc].mean().reindex(BR).round(4).to_string()); print(a1.groupby('分支')[mc].median().reindex(BR).round(4).to_string())
print('\n== 按骨干平均')
for met in ('点AUPRC', '点VUS_PR', '点AUROC'):
    print(f'-- {met}'); print(a1.pivot_table(index='骨干', columns='分支', values=met)[BR].round(4).to_string())
print('\n== F1@α、误报率、检出率（20 任务平均）')
print(M.groupby(['分支', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(BR, level=0).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '点AUROC', '召回@误报1%'):
    print(f'\n== {met}：任务 × 分支'); print(a1.pivot_table(index=['数据集', '骨干'], columns='分支', values=met)[BR].round(3).to_string())
print('\n== 误报率 / F1（α=1）：任务 × 分支')
print(a1.pivot_table(index=['数据集', '骨干'], columns='分支', values='误报率')[BR].round(3).to_string())
print(a1.pivot_table(index=['数据集', '骨干'], columns='分支', values='点F1_alpha')[BR].round(3).to_string())

print('\n== 逐格胜负（4 指标 × 3 α × 20 任务 = 240 格；阈值 1e-4）')
rows = []
for x, y in (('P4', 'P1'), ('P4', 'P2'), ('P4', 'P3'), ('P3', 'P1'), ('P2', 'P1'), ('P1', 'P0'), ('P4', 'P0')):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        d = M[M.alpha == al].set_index(['数据集', '骨干', '分支'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            for ds, bb in d.xs('P1', level='分支').index:
                v = d.loc[(ds, bb, x), met] - d.loc[(ds, bb, y), met]; w += v > 1e-4; l += v < -1e-4
    rows.append(dict(比较=f'{x} vs {y}', 胜=int(w), 负=int(l), 平=240 - int(w) - int(l)))
print(pd.DataFrame(rows).to_string(index=False))

print('\n== 持续异常段（≥512 窗）四分段超验证 99 分位比例（有持续段的任务）')
sc = [k for k in M.columns if k.startswith('持续段第')]
print(a1[a1['持续段数'] > 0].pivot_table(index=['数据集', '骨干'], columns='分支', values=sc[-1])[BR].round(3).to_string())
print(a1[a1['持续段数'] > 0].groupby('分支')[sc].mean().reindex(BR).round(3).to_string())
print('\n== 水平项（分数 − R）：正常 / 异常窗非零比例（α=1）')
print(a1.pivot_table(index=['数据集', '骨干'], columns='分支', values=['水平项非零比例_正常窗', '水平项非零比例_异常窗'])[[(v, b) for v in ('水平项非零比例_正常窗', '水平项非零比例_异常窗') for b in ('P1', 'P4')]].round(3).to_string())
