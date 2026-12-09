"""Step 10 汇总：python summarize_rk.py > summary.txt"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/逐任务授权与对齐.csv'); P = pd.read_csv(f'{HERE}/机制探针.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
V = ['D0', 'D1', 'D2']; a1 = M[M.alpha == 1.0]

print('== 机制探针')
d = P[~P['变换'].isin(['核对', '阈值'])]
for q in ('窗口分数 变换后/变换前 中位比', '窗口分数 最大绝对变化', '授权比例 变换前', '授权比例 变换后'):
    print(f'-- {q}'); print(d[d['量'] == q].pivot_table(index=['变换', '见证'], columns='数据集', values='值').round(4).to_string())
print(P[P['变换'].isin(['核对', '阈值'])].pivot_table(index=['变换', '量', '见证'], columns='数据集', values='值').round(4).to_string())

mc = ['点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%']
print('\n== 20 任务平均 / 中位数'); print(a1.groupby('变体')[mc].mean().reindex(V).round(4).to_string()); print(a1.groupby('变体')[mc].median().reindex(V).round(4).to_string())
print('\n== F1@α、误报率、检出率'); print(M.groupby(['变体', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(V, level=0).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '点AUROC', '召回@误报1%', '误报率', '点F1_alpha'):
    print(f'\n== {met}（α=1）：任务 × 变体'); print(a1.pivot_table(index=['数据集', '骨干'], columns='变体', values=met)[V].round(3).to_string())
print('\n== 逐格胜负（240 格）')
rows = []
for x, y in (('D1', 'D0'), ('D2', 'D0'), ('D2', 'D1')):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        dd = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            for ds, bb in dd.xs('D0', level='变体').index:
                if (ds, bb, x) not in dd.index or (ds, bb, y) not in dd.index:
                    continue
                v = dd.loc[(ds, bb, x), met] - dd.loc[(ds, bb, y), met]; w += v > 1e-4; l += v < -1e-4
    rows.append(dict(比较=f'{x} vs {y}', 胜=int(w), 负=int(l), 平=240 - int(w) - int(l)))
print(pd.DataFrame(rows).to_string(index=False))
print('\n== 授权与对齐（任务 × 变体）')
c = ['数据集', '骨干', '变体', 'τ', '授权比例', '授权比例_全正常批', '授权比例_混合批', '授权比例_全异常批', '授权比例_持续段内', '含平坦通道批比例', '授权比例_含平坦通道批',
     '授权比例_含平坦通道批_全异常', '正常窗R中位比_相对D0', '正常窗R中位比_相对未适应R0', '异常窗R中位比_相对未适应R0']
print(S[c].round(3).to_string(index=False))
print(S.groupby('变体')[c[4:]].mean().reindex(V).round(3).to_string())
print(S.groupby(['数据集', '变体'])[['授权比例_全正常批', '授权比例_混合批', '授权比例_全异常批', '授权比例_持续段内', '正常窗R中位比_相对未适应R0']].mean().round(3).to_string())
print('\n== 持续段：段内 R / R0 四分段（衰减）与段末超验证 99 分位')
sr = [k for k in S.columns if k.startswith('持续段第')]
print(S[S[sr[0]].notna()].groupby(['数据集', '变体'])[sr].mean().round(3).to_string())
sc = [k for k in M.columns if k.startswith('持续段第')]
print(a1[a1['持续段数'] > 0].groupby(['数据集', '变体'])[sc].mean().round(3).to_string())
