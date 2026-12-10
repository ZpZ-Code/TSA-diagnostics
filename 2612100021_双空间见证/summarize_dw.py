"""Step 11 汇总：python summarize_dw.py > summary.txt"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/逐任务见证分量与授权.csv'); P = pd.read_csv(f'{HERE}/等价与探针.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
V = ['S0', 'S1', 'S2']; a1 = M[M.alpha == 1.0]

print('== 等价性（离线）'); print(P[P['变换'].isin(['等价', '阈值'])].pivot_table(index=['变换', '量', '见证'], columns='数据集', values='值').to_string())
print('\n== 等价性（在线，S1 vs S0）')
print(S[S['变体'] == 'S1'][['数据集', '骨干', 'S1与S0逐窗口授权完全相同', '与S0授权不同的窗口数', '分数与S0最大相对差', '验证分数与S0最大绝对差', '分解最大相对差']].to_string(index=False))
d = P[~P['变换'].isin(['等价', '阈值'])]
for q in ('变换后/变换前 中位比', '授权比例'):
    print(f'\n== 探针：{q}'); print(d[d['量'] == q].pivot_table(index=['变换', '见证'], columns='数据集', values='值').round(3).to_string())
print(d[(d['见证'] == 'cross') & d['量'].str.contains('比例')].pivot_table(index='量', columns='数据集', values='值').round(3).to_string())

print('\n== 见证分量窗口分数中位数（S1 轨迹 = S0 轨迹；S2 轨迹）')
c = [k for k in S.columns if k.endswith(('_中位_验证流', '_中位_测试正常', '_中位_测试异常'))] + ['交叉项为负比例_验证流', '交叉项为负比例_测试正常', '交叉项为负比例_测试异常', '抵消与交叉项为负一致']
print(S[S['变体'].isin(['S1', 'S2'])][['数据集', '骨干', '变体'] + c].round(3).to_string(index=False))
print(S[S['变体'].isin(['S1', 'S2'])].groupby('变体')[c[:-1]].median().round(3).to_string())

mc = ['点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%']
print('\n== 20 任务平均 / 中位数'); print(a1.groupby('变体')[mc].mean().reindex(V).round(4).to_string()); print(a1.groupby('变体')[mc].median().reindex(V).round(4).to_string())
print('\n== F1@α、误报率、检出率'); print(M.groupby(['变体', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(V, level=0).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '点AUROC', '误报率', '点F1_alpha'):
    print(f'\n== {met}（α=1）'); print(a1.pivot_table(index=['数据集', '骨干'], columns='变体', values=met)[V].round(3).to_string())
print('\n== 逐格胜负（240 格）')
rows = []
for x, y in (('S1', 'S0'), ('S2', 'S0')):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        dd = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            for ds, bb in dd.xs('S0', level='变体').index:
                if (ds, bb, x) in dd.index:
                    v = dd.loc[(ds, bb, x), met] - dd.loc[(ds, bb, y), met]; w += v > 1e-4; l += v < -1e-4
    rows.append(dict(比较=f'{x} vs {y}', 胜=int(w), 负=int(l), 平=240 - int(w) - int(l)))
print(pd.DataFrame(rows).to_string(index=False))
print('\n== 授权与对齐')
c2 = ['授权比例', '授权比例_全正常批', '授权比例_混合批', '授权比例_全异常批', '授权比例_持续段内', '授权比例_含平坦通道批_全异常', '正常窗R中位比_相对S0', '正常窗R中位比_相对未适应R0']
print(S.groupby('变体')[c2].mean().reindex(V).round(3).to_string())
print(S.groupby(['数据集', '变体'])[c2].mean().round(3).to_string())
sr = [k for k in S.columns if k.startswith('持续段第')]
print('\n== 持续段 R / R0'); print(S[S[sr[0]].notna()].groupby(['数据集', '变体'])[sr].mean().round(3).to_string())
sc = [k for k in M.columns if k.startswith('持续段第')]
print(a1[a1['持续段数'] > 0].groupby(['数据集', '变体'])[sc].mean().round(3).to_string())
print('\n== 见证计算耗时（秒，测试流）'); print(S[S['变体'].isin(['S1', 'S2'])].groupby(['变体', '骨干'])['见证计算秒'].mean().round(2).to_string())
