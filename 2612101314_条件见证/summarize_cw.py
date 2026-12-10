"""Step 15 汇总：python summarize_cw.py > summary.txt"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/逐任务状态与授权.csv'); P1 = pd.read_csv(f'{HERE}/源域条件预测.csv')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 500)
V = ['C0', 'C1', 'C2', 'C3']; a1 = M[M.alpha == 1.0]
mc = ['点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha', '误报率', '检出率']
print('== 20 任务平均（α=1）'); print(a1.groupby('变体')[mc].mean().reindex(V).round(4).to_string())
print('\n== 三个 α 平均'); print(M.groupby('变体')[['点F1_alpha', '误报率', '检出率']].mean().reindex(V).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '误报率', '检出率'):
    print(f'\n== 按数据集 {met}（α=1）'); print(a1.pivot_table(index='数据集', columns='变体', values=met)[V].round(4).to_string())
print('\n== 逐任务 AUPRC（α=1）'); print(a1.pivot_table(index=['数据集', '骨干'], columns='变体', values='点AUPRC')[V].round(3).to_string())
print('\n== 逐格胜负（240 格，|差| > 1e-4）')
CON = (('C1', 'C0'), ('C2', 'C0'), ('C3', 'C0'), ('C2', 'C1'), ('C2', 'C3'))
rows = []
for x, y in CON:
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
for al in (0.5, 1.0, 5.0):
    X = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
    for met in (mc if al == 1.0 else ['点F1_alpha', '误报率', '检出率']):
        for x, y in CON:
            v = (X.xs(x, level='变体')[met] - X.xs(y, level='变体')[met]).to_numpy()
            bs = rng.choice(v, (10000, len(v))).mean(1); nz = v[np.abs(v) > 1e-12]
            out.append(dict(alpha=al, 指标=met, 对比=f'{x}−{y}', 均值=v.mean(), 中位=np.median(v), 正=int((v > 1e-4).sum()), 负=int((v < -1e-4).sum()),
                            CI低=np.quantile(bs, 0.025), CI高=np.quantile(bs, 0.975), Wilcoxon_p=wilcoxon(nz).pvalue if len(nz) >= 5 else np.nan))
O = pd.DataFrame(out)
print(O.round(4).to_string(index=False))
print('\n== 配对效应按数据集（α=1，AUPRC / 误报率）')
for x, y in CON:
    X = a1.set_index(['数据集', '骨干', '变体'])
    d = (X.xs(x, level='变体')[['点AUPRC', '点VUS_PR', '误报率']] - X.xs(y, level='变体')[['点AUPRC', '点VUS_PR', '误报率']]).groupby(level='数据集').mean()
    print(f'{x}−{y}'); print(d.round(4).to_string())
print('\n== 条件见证的区分能力（C0 轨迹 = 原版状态，条件见证只记录）')
c1 = ['单视角放行数_全正常批', '单视角放行数_全异常批', '单视角放行中p_b_全正常批', '单视角放行中p_b_全异常批', '单视角放行_批中位误差AUROC',
      '超带豁免占比_正常窗', '超带豁免占比_异常窗', '超带豁免中p_i_正常窗', '超带豁免中p_i_异常窗']
C0 = S[S['变体'] == 'C0']
print(C0.groupby('数据集')[c1].agg(['mean']).round(3).to_string()); print(C0[c1].mean().round(3).to_string())
print(C0[['数据集', '骨干'] + c1].round(3).to_string(index=False))
print('\n== 实际授权')
c2 = ['跟随率_全正常批', '跟随率_全异常批', '跟随被拦_全正常批', '跟随被拦_全异常批', '豁免撤销_正常窗', '豁免撤销_异常窗']
print(S.groupby('变体')[c2].mean().reindex(V).round(4).to_string()); print(S.groupby(['数据集', '变体'])[c2].mean().round(4).to_string())
print('\n== 持续段'); Sg = S[S['持续段数'] > 0]
c3 = ['段内跟随率', '段内跟随被拦', 'm漂移', '恢复期误报'] + [k for k in S.columns if k.startswith('段内第')]
print(Sg.groupby('变体')[c3].mean().reindex(V).round(3).to_string())
print(Sg.groupby(['数据集', '变体'])[['段内跟随率', 'm漂移', '恢复期误报'] + [k for k in S.columns if '超阈' in k]].mean().round(3).to_string())
print('\n== 正常适应'); c4 = ['正常窗误报率_α1', '正常窗中E造成的误报', '正常窗E大于0比例', '异常窗E大于0比例']
print(S.groupby('变体')[c4].mean().reindex(V).round(4).to_string()); print(S.groupby(['数据集', '变体'])[c4].mean().round(4).to_string())
print('\n== 成本（秒）'); print(S.groupby('变体')[['条件见证秒', '测试流秒']].mean().reindex(V).round(2).to_string())
print(P1[P1['模型'] != '零变化'].groupby('模型')[['源域状态秒', '线性秒', '非线性训练秒']].mean().round(2).to_string())
