"""适配异常信息衰减诊断：汇总 逐任务指标.csv 与 逐任务误差变化.csv，打印报告用的表格。  python summarize_att.py"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); M['alpha'] = M.alpha.astype(float)
Dv = pd.read_csv(f'{HERE}/逐任务误差变化.csv')
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
OR = ['R0', 'R1', 'R2', 'R0+E', 'R1+E', 'R2+E', 'E']
a1 = M[M.alpha == 1.0]

print('== 核对（每任务一行，取 R0 分支 α=1）')
c = a1[a1['分支'] == 'R0'][['数据集', '骨干', 'R0与NoTTA相关', 'R0与NoTTA最大相对差', 'R2加E与在线分数最大相对差']]
print(c.to_string(index=False))

print('\n== 各分支：排序指标与固定误报率召回（20 个任务平均，α 无关）')
cols = ['窗口AUROC', '窗口AUPRC', '点AUROC', '点VUS_PR', '召回@误报1%', '召回@误报5%']
print(a1.groupby('分支')[cols].mean().reindex(OR).round(4).to_string())
print('\n== 各分支：中位数（20 个任务）')
print(a1.groupby('分支')[cols].median().reindex(OR).round(4).to_string())

print('\n== 各分支：F1@α、窗口误报率、检出率（20 个任务平均）')
print(M.groupby(['分支', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(OR, level=0).round(4).to_string())

for met in ('窗口AUPRC', '点VUS_PR', '召回@误报1%'):
    print(f'\n== {met}：数据集 × 骨干（α 无关）')
    P = a1.pivot_table(index=['数据集', '骨干'], columns='分支', values=met)[OR]
    print(P.round(3).to_string())

print('\n== 误差变化分布（逐窗口，通道平均；每任务的分位数再取 20 个任务的中位数）')
d = Dv[Dv['类别'].isin(['正常', '异常'])]
print(d.groupby(['量', '类别'])[['q10', 'q25', 'q50', 'q75', 'q90', '下降比例']].median().round(4).to_string())
print('\n== R1/R0、R2/R1 的中位数：数据集 × 骨干 × 类别')
x = d[d['量'].isin(['R1/R0', 'R2/R1'])].pivot_table(index=['数据集', '骨干'], columns=['量', '类别'], values='q50')
print(x.round(3).to_string())
print('\n== 下降比例（R1<R0、R2<R1 的窗口比例）：数据集 × 骨干 × 类别')
y = d[d['量'].isin(['R0−R1', 'R1−R2'])].pivot_table(index=['数据集', '骨干'], columns=['量', '类别'], values='下降比例')
print(y.round(3).to_string())

print('\n== 持续异常段（≥ 512 个连续异常窗口）的四分段中位数')
s = Dv[Dv['类别'].astype(str).str.startswith('持续段')]
print(s[['数据集', '骨干', '类别', '量', 'R0中位数', 'R1中位数', 'R2中位数', 'R1比R0中位数', 'R2比R1中位数', 'E非零比例']].round(4).to_string(index=False))
