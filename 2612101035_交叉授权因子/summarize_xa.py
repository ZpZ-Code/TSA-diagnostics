"""Step 13 汇总：python summarize_xa.py > summary.txt"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/逐任务状态与授权.csv'); I = pd.read_csv(f'{HERE}/交互效应.csv')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 500)
V = ['F1A2', 'F1A1', 'F1A3', 'F2A1', 'F2A2', 'F2A3', 'R']; a1 = M[M.alpha == 1.0]
mc = ['点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha', '误报率', '检出率']

print('== 20 任务平均（α=1；F1@α、误报率、检出率按 α=1 阈值）'); print(a1.groupby('变体')[mc].mean().reindex(V).round(4).to_string())
print('\n== 三个 α 平均的 F1@α / 误报率'); print(M.groupby('变体')[['点F1_alpha', '误报率', '检出率']].mean().reindex(V).round(4).to_string())
print('\n== 按数据集平均 AUPRC / VUS-PR（α=1）')
print(a1.pivot_table(index='数据集', columns='变体', values='点AUPRC')[V].round(3).to_string())
print(a1.pivot_table(index='数据集', columns='变体', values='点VUS_PR')[V].round(3).to_string())
print('\n== 逐格胜负：各变体 vs F1A2（四指标 × 三 α × 20 任务 = 240 格，|差| > 1e-4 记胜负）')
rows = []
for v in V[1:]:
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        X = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            d = X.xs(v, level='变体')[met] - X.xs('F1A2', level='变体')[met]
            w += int((d > 1e-4).sum()); l += int((d < -1e-4).sum())
    rows.append(dict(变体=v, 胜=w, 负=l, 平=240 - w - l))
print(pd.DataFrame(rows).to_string(index=False))

print('\n== 任务级配对效应（值 > 0 表示前者更好；误报率 > 0 表示前者误报更多）')
out = []
rng = np.random.default_rng(0)
for (al, met, con), g in I.groupby(['alpha', '指标', '对比'], sort=False):
    x = g['值'].to_numpy()
    bs = rng.choice(x, (10000, len(x))).mean(1)
    try:
        p = wilcoxon(x[np.abs(x) > 1e-12]).pvalue if (np.abs(x) > 1e-12).sum() >= 5 else np.nan
    except ValueError:
        p = np.nan
    out.append(dict(alpha=al, 指标=met, 对比=con, 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                    CI低=np.quantile(bs, 0.025), CI高=np.quantile(bs, 0.975), Wilcoxon_p=p))
O = pd.DataFrame(out)
print(O[O.alpha == 1.0].drop(columns='alpha').round(4).to_string(index=False))
print('\n（α = 0.5 / 5 的 F1@α、误报率）'); print(O[O.alpha != 1.0].round(4).to_string(index=False))
print('\n== 交互对比按数据集（α=1，均值）')
for con in ('交互 {F1,F2}×{A2,A3}', '交互 {F1,F2}×{A2,A1}', '原版−随机频率对照(F1A2−R)'):
    g = I[(I.alpha == 1.0) & (I['对比'] == con)]
    print(con); print(g.pivot_table(index='数据集', columns='指标', values='值').round(4).to_string())

print('\n== 实际更新率（批 × 通道）')
c1 = ['源域跟随放行率', '源域扩展放行率', '跟随率', '扩展率', '跟随率_全正常批', '跟随率_混合批', '跟随率_全异常批', '扩展率_全正常批', '扩展率_混合批', '扩展率_全异常批',
      '跟随只因区间扩展_全正常批', '跟随只因区间扩展_全异常批', '最终区间宽度增量']
print(S.groupby('变体')[c1].mean().reindex(V).round(3).to_string())
print(S.groupby(['数据集', '变体'])[['跟随率_全正常批', '跟随率_全异常批', '扩展率_全正常批', '扩展率_全异常批', '跟随只因区间扩展_全异常批']].mean().round(3).to_string())
print('\n== 持续段：共同漂移与污染（有持续段的任务平均）')
c2 = ['持续段数', '段内跟随率', '段内扩展率', '区间放行跟随', '跟随放行扩展', '双向放行通道', '起点双拒', '全段双拒且冻结', 'm漂移', '区间加宽', '恢复期误报']
Sg = S[S['持续段数'] > 0]
print(Sg.groupby('变体')[c2].mean().reindex(V).round(3).to_string())
print(Sg.groupby(['数据集', '变体'])[c2].mean().round(3).to_string())
c3 = [k for k in S.columns if k.startswith('段内第')]
print('\n== 持续段四分段（R/R0、E、超阈比例）'); print(Sg.groupby('变体')[c3].mean().reindex(V).round(3).to_string())
print(Sg.groupby(['数据集', '变体'])[[k for k in c3 if '超阈' in k or 'E' in k]].mean().round(3).to_string())
print('\n== 正常适应与保序流授权')
c4 = ['正常窗R比R0中位', '正常窗E大于0比例', '异常窗E大于0比例', '正常窗误报率_α1', '正常窗中E造成的误报', 'ω_正常窗', 'ω_异常窗', 'ω_持续段内']
print(S.groupby('变体')[c4].mean().reindex(V).round(4).to_string())
print(S.groupby(['数据集', '变体'])[['正常窗误报率_α1', '正常窗中E造成的误报', '正常窗R比R0中位']].mean().round(4).to_string())
print('\nω 与 F1A2 逐窗口相同的（任务, 变体）比例：', S['ω与F1A2逐窗口相同'].mean())
