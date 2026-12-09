"""正常参照归一化（Step 6）：汇总三个数据文件，打印报告用的表格。  python summarize_rn.py"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv')
P = pd.read_csv(f'{HERE}/探针响应.csv')
Tr = pd.read_csv(f'{HERE}/逐任务轨迹.csv')
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500)
OR = ['N0', 'N1', 'N2', 'R2+E']
a1 = M[M.alpha == 1.0]

print('== 核对（每任务一行）')
c = a1[a1['分支'] == 'N0'][['数据集', '骨干', 'N0与NoTTA相关', 'N0与NoTTA最大相对差', 'R2加E与在线分数最大相对差'] + [k for k in M.columns if k.startswith('单测')]]
print(c.to_string(index=False))

print('\n== 探针：全部通道同时平移，κ 通道中位数（行：任务 × 组；列：δ）')
for md in ('全部通道同时', '单通道'):
    x = P[P['平移方式'] == md].pivot_table(index=['数据集', '骨干', '组'], columns='δ', values='κ_通道中位数')
    print(f'-- {md}：κ'); print(x.round(3).to_string())
    y = P[P['平移方式'] == md].pivot_table(index=['数据集', '骨干', '组'], columns='δ', values='相对N0δ0倍数_通道中位数')
    print(f'-- {md}：误差 / N0 在 δ=0 的误差（通道中位数）'); print(y.round(2).to_string())

print('\n== 归一化偏移 |u| 分布')
u = Tr[Tr['类别'] == '归一化偏移|u|']
print(u.pivot_table(index=['数据集', '骨干', '量'], columns='范围', values='q50').round(2).to_string())
print(u.pivot_table(index=['数据集', '骨干', '量'], columns='范围', values='大于3比例').round(3).to_string())

cols = ['验证均值比N0', '验证中位数比N0', '测试正常中位数比N0', '点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%', '召回@误报5%']
print('\n== 各分支 10 任务平均 / 中位数')
print(a1.groupby('分支')[cols].mean().reindex(OR).round(4).to_string())
print(a1.groupby('分支')[cols].median().reindex(OR).round(4).to_string())
print('\n== F1@α、误报率、检出率（10 任务平均）')
print(M.groupby(['分支', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(OR, level=0).round(4).to_string())
for met in ('验证中位数比N0', '点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%', '误报率', '点F1_alpha'):
    print(f'\n== {met}：任务 × 分支（α=1）')
    print(a1.pivot_table(index=['数据集', '骨干'], columns='分支', values=met)[OR].round(3).to_string())
print('\n== 水平分组（α=1；事后诊断）')
g = a1.pivot_table(index=['数据集', '骨干'], columns='分支',
                   values=['水平偏离异常_召回@误报1%', '非水平偏离异常_召回@误报1%', '水平偏离正常_误报率α1', '非水平偏离正常_误报率α1'])
print(g.round(3).to_string())
print(a1[a1['分支'] == 'N0'][['数据集', '骨干', '水平偏离异常窗比例', '水平偏离正常窗比例']].round(3).to_string(index=False))
print('\n== 持续异常段四分段')
s = Tr[Tr['类别'].astype(str).str.startswith('持续段')]
print(s[['数据集', '骨干', '类别', '范围', 'N0中位数', 'N1中位数', 'N2中位数', 'N1比N0中位数', 'N2比N0中位数',
         'N0超验证99分位比例', 'N1超验证99分位比例', 'N2超验证99分位比例']].round(3).to_string(index=False))
