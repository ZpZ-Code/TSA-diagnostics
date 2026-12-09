"""Step 9 汇总：python summarize_iv.py > summary.txt"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); A = pd.read_csv(f'{HERE}/逐任务近似误差.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
a1 = M[M.alpha == 1.0]
CELLS = [('局部损失', 'T0'), ('局部损失', 'T1'), ('精确损失', 'T0'), ('精确损失', 'T1')]

print('== 核对')
print(A[['损失', '数据集', '骨干', '在线分数与Step5最大相对差', 'T0重组与在线分数最大相对差', '验证段_恒等流_Rexact与Rlocal最大相对差', '往返误差最大', '斜率最小', '斜率最大']].round(6).to_string(index=False))
mc = ['点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%']
print('\n== 2×2：20 任务平均（α 无关）'); print(a1.groupby(['损失', '分支'])[mc].mean().round(4).to_string())
print(a1.groupby(['损失', '分支'])[mc].median().round(4).to_string())
print('\n== 2×2：F1@α、误报率、检出率'); print(M.groupby(['损失', '分支', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '点AUROC', '误报率', '点F1_alpha'):
    print(f'\n== {met}（α=1）：任务 × 2×2'); print(a1.pivot_table(index=['数据集', '骨干'], columns=['损失', '分支'], values=met)[CELLS].round(3).to_string())
print('\n== 逐格胜负（240 格）')
rows = []
for x, y in ((('局部损失', 'T1'), ('局部损失', 'T0')), (('精确损失', 'T0'), ('局部损失', 'T0')), (('精确损失', 'T1'), ('局部损失', 'T0')),
             (('精确损失', 'T1'), ('精确损失', 'T0')), (('精确损失', 'T1'), ('局部损失', 'T1'))):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        d = M[M.alpha == al].set_index(['损失', '分支', '数据集', '骨干'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            for ds, bb in d.xs(('局部损失', 'T0'), level=('损失', '分支')).index:
                if (x + (ds, bb)) not in d.index:
                    continue
                v = d.loc[x + (ds, bb), met] - d.loc[y + (ds, bb), met]; w += v > 1e-4; l += v < -1e-4
    rows.append(dict(比较=f'{x[0]}·{x[1]} vs {y[0]}·{y[1]}', 胜=int(w), 负=int(l), 平=240 - int(w) - int(l)))
print(pd.DataFrame(rows).to_string(index=False))
print('\n== 近似误差与跨段（两条轨迹）')
c = ['损失', '数据集', '骨干', '验证段跨段比例', '测试段跨段比例_正常窗', '测试段跨段比例_异常窗', '比值_正常_q05', '比值_正常_q50', '比值_正常_q95', '比值_异常_q05', '比值_异常_q50',
     '比值_异常_q95', '偏差超10pct窗口比例_正常', '偏差超10pct窗口比例_异常', 'R_exact均值比R_local均值_正常', 'R_exact均值比R_local均值_异常', '计时_Rexact额外秒', '计时_原评分秒']
print(A[c].round(3).to_string(index=False))
print(A.groupby('损失')[c[3:16]].median().round(3).to_string())
print('\n== 持续段（≥512 窗）：段末四分段超验证 99 分位比例（2×2）与段内 R_exact/R_local 中位')
sc = [k for k in M.columns if k.startswith('持续段第')]
print(a1[a1['持续段数'] > 0].pivot_table(index=['数据集', '骨干'], columns=['损失', '分支'], values=sc[-1])[CELLS].round(3).to_string())
print(a1[a1['持续段数'] > 0].groupby(['损失', '分支'])[sc].mean().round(3).to_string())
sr = [k for k in A.columns if k.startswith('持续段第')]
print(A[A['持续段数'] > 0][['损失', '数据集', '骨干'] + sr].round(3).to_string(index=False))
