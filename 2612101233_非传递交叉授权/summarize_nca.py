"""Step 14 汇总：python summarize_nca.py > summary.txt"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/逐任务状态与授权.csv'); P = pd.read_csv(f'{HERE}/配对效应.csv')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 500)
V = ['N0', 'N1', 'N2']; a1 = M[M.alpha == 1.0]
mc = ['点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha', '误报率', '检出率']
print('== 20 任务平均（α=1）'); print(a1.groupby('变体')[mc].mean().reindex(V).round(4).to_string())
print('\n== 三个 α 平均'); print(M.groupby('变体')[['点F1_alpha', '误报率', '检出率']].mean().reindex(V).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '误报率'):
    print(f'\n== 按数据集 {met}（α=1）'); print(a1.pivot_table(index='数据集', columns='变体', values=met)[V].round(4).to_string())
print('\n== 逐任务 AUPRC（α=1）'); print(a1.pivot_table(index=['数据集', '骨干'], columns='变体', values='点AUPRC')[V].round(3).to_string())
print('\n== 逐格胜负（240 格，|差| > 1e-4）')
rows = []
for x, y in (('N2', 'N0'), ('N1', 'N0'), ('N2', 'N1')):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        X = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            d = X.xs(x, level='变体')[met] - X.xs(y, level='变体')[met]
            w += int((d > 1e-4).sum()); l += int((d < -1e-4).sum())
    rows.append(dict(比较=f'{x} vs {y}', 胜=w, 负=l, 平=240 - w - l))
print(pd.DataFrame(rows).to_string(index=False))
print('\n== 任务级配对效应')
rng = np.random.default_rng(0); out = []
for (al, met, con), g in P.groupby(['alpha', '指标', '对比'], sort=False):
    x = g['值'].to_numpy(); bs = rng.choice(x, (10000, len(x))).mean(1)
    nz = x[np.abs(x) > 1e-12]
    p = wilcoxon(nz).pvalue if len(nz) >= 5 else np.nan
    out.append(dict(alpha=al, 指标=met, 对比=con, 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                    CI低=np.quantile(bs, 0.025), CI高=np.quantile(bs, 0.975), Wilcoxon_p=p))
print(pd.DataFrame(out).round(4).to_string(index=False))
print('\n== 配对效应按数据集（α=1，均值）')
for con in ('N2−N0', 'N1−N0', 'N2−N1'):
    print(con); print(P[(P.alpha == 1.0) & (P['对比'] == con)].pivot_table(index='数据集', columns='指标', values='值').round(4).to_string())
print('\n== h 放行率与实际更新率（批 × 通道）')
c1 = ['h放行率', 'h放行率_全正常批', 'h放行率_混合批', 'h放行率_全异常批', 'h放行率_持续段内', '跟随率_全正常批', '跟随率_全异常批', '扩展率_全正常批', '扩展率_全异常批',
      '跟随被拦_全正常批', '跟随被拦_全异常批', '扩展被拦_全正常批', '扩展被拦_全异常批']
print(S.groupby('变体')[c1].mean().reindex(V).round(3).to_string())
print(S.groupby(['数据集', '变体'])[c1].mean().round(3).to_string())
print('\n== 越过确认参照的继承、确认参照写入与差距')
c2 = ['跟随越过确认_全正常批', '跟随越过确认_全异常批', '扩展越过确认_全正常批', '扩展越过确认_全异常批', '确认写入_全正常批', '确认写入_全异常批',
      'm与m星差_全程中位', 'm与m星差_终值', '区间宽度增量_终值', '确认区间宽度增量_终值', '区间宽度差_终值']
print(S.groupby('变体')[c2].mean().reindex(V).round(3).to_string())
print(S.groupby(['数据集', '变体'])[c2].mean().round(3).to_string())
print('\n== 持续段：共同漂移与证据保持（有持续段的任务）')
Sg = S[S['持续段数'] > 0]
c3 = ['段内跟随率', '段内扩展率', '段内确认写入', '区间放行跟随', '跟随放行扩展', '双向放行通道', 'm漂移', '区间加宽', '恢复期误报']
print(Sg.groupby('变体')[c3].mean().reindex(V).round(3).to_string()); print(Sg.groupby(['数据集', '变体'])[c3].mean().round(3).to_string())
c4 = [k for k in S.columns if k.startswith('段内第')]
print(Sg.groupby('变体')[c4].mean().reindex(V).round(3).to_string())
print(Sg.groupby(['数据集', '变体'])[[k for k in c4 if '超阈' in k]].mean().round(3).to_string())
print('\n== 正常适应')
c5 = ['正常窗R比R0中位', '正常窗E大于0比例', '异常窗E大于0比例', '正常窗误报率_α1', '正常窗中E造成的误报']
print(S.groupby('变体')[c5].mean().reindex(V).round(4).to_string()); print(S.groupby(['数据集', '变体'])[c5].mean().round(4).to_string())
print('\nω 与 N0 逐窗口相同的比例：', S['ω与N0逐窗口相同'].mean())
