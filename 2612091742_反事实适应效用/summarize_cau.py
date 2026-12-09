"""Step 7 汇总：读三个数据文件，打印报告用的表格。  python summarize_cau.py > summary.txt"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(f'{HERE}/逐任务指标.csv'); S = pd.read_csv(f'{HERE}/源域效用.csv'); St = pd.read_csv(f'{HERE}/逐任务状态.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 600)
POL = ['U0', 'U1', 'U2', 'CU', 'CH']
a1 = M[M.alpha == 1.0]

print('== 核对：U0 与 Step 5 的 B5_8+G2 在线分数')
print(a1[a1['策略'] == 'U0'][['数据集', '骨干', '与B58G2相关', '与B58G2最大相对差']].to_string(index=False))

print('\n== 源域：效用目标分布与重构分量（U2 行；U1 目标相同）')
s2 = S[S['策略'] == 'U2']
print(s2[['数据集', '骨干', '划分', '样本数', '决策时刻数', '正比例', '零比例', '负比例', 'y_q05', 'y_q50', 'y_q95', '重构分量非零比例', '重构分量幅度占比',
          '重构分量与水平分量反号比例', '振幅判决放行比例']].round(4).to_string(index=False))
print('\n== 源域：预测能力（留出 = 验证段）')
for pol in ('U1', 'U2'):
    x = S[(S['策略'] == pol)]
    print(f'-- {pol}')
    print(x[['数据集', '骨干', '划分', '策略放行比例', '符号准确率_策略', '平衡准确率_策略', '符号准确率_恒放行', '符号准确率_恒拒绝', '符号准确率_振幅规则', 'Spearman',
             '压缩效用_策略', '压缩效用_恒放行', '压缩效用_振幅规则', '压缩效用_先知', '压缩效用增益']].round(3).to_string(index=False))
print('\n== 源域：20 任务平均（按策略 × 划分）')
cols = ['策略放行比例', '符号准确率_策略', '平衡准确率_策略', '符号准确率_恒放行', '符号准确率_恒拒绝', '符号准确率_振幅规则', 'Spearman', '压缩效用_策略',
        '压缩效用_恒放行', '压缩效用_振幅规则', '压缩效用_先知', '压缩效用增益']
print(S.groupby(['策略', '划分'])[cols].mean().round(3).to_string())
print(S.groupby(['策略', '划分'])[cols].median().round(3).to_string())
print('\n== 源域：U2 − U1（留出）')
h = S[S['划分'].str.startswith('留出')].pivot_table(index=['数据集', '骨干'], columns='策略', values=['符号准确率_策略', 'Spearman', '压缩效用增益', '策略放行比例'])
print(h.round(3).to_string())

mc = ['点AUROC', '点AUPRC', '点VUS_PR', '召回@误报1%', '召回@误报5%']
print('\n== 测试：20 任务平均（α 无关指标）')
print(a1.groupby('策略')[mc].mean().reindex(POL).round(4).to_string())
print(a1.groupby('策略')[mc].median().reindex(POL).round(4).to_string())
print('\n== 测试：F1@α、误报率、检出率（20 任务平均）')
print(M.groupby(['策略', 'alpha'])[['点F1_alpha', '误报率', '检出率']].mean().reindex(POL, level=0).round(4).to_string())
for met in ('点AUPRC', '点VUS_PR', '点AUROC', '召回@误报1%'):
    print(f'\n== {met}：任务 × 策略')
    print(a1.pivot_table(index=['数据集', '骨干'], columns='策略', values=met)[POL].round(3).to_string())
for al in (1.0,):
    print(f'\n== 误报率 / F1（α={al}）：任务 × 策略')
    x = M[M.alpha == al]
    print(x.pivot_table(index=['数据集', '骨干'], columns='策略', values='误报率')[POL].round(3).to_string())
    print(x.pivot_table(index=['数据集', '骨干'], columns='策略', values='点F1_alpha')[POL].round(3).to_string())
print('\n== 测试：相对 U0 的逐格胜负（四项指标 × 3 个 α，20 任务 = 240 格；AUROC/AUPRC/VUS 每 α 重复计入）')
rows = []
for pol in ('U1', 'U2', 'CU', 'CH'):
    w = l = 0
    for al in (0.5, 1.0, 5.0):
        x = M[M.alpha == al].set_index(['数据集', '骨干', '策略'])
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            for (ds, bb) in x.xs('U0', level='策略').index:
                if (ds, bb, pol) not in x.index:
                    continue
                d = x.loc[(ds, bb, pol), met] - x.loc[(ds, bb, 'U0'), met]
                w += d > 1e-4; l += d < -1e-4
    rows.append(dict(策略=pol, 胜=int(w), 负=int(l), 平=240 - int(w) - int(l)))
print(pd.DataFrame(rows).to_string(index=False))

print('\n== 测试：动作分布与状态污染')
print(St[['数据集', '骨干', '策略', '放行比例', '放行比例_全正常批', '放行比例_含异常批', '振幅判决放行比例', '与振幅判决一致率', '验证段放行比例',
          '持续段数', '段内放行比例', '段内m漂移_通道中位数', '段首四分段超验证99比例', '段末四分段超验证99比例', '段末四分段E非零比例']].round(3).to_string(index=False))
print(St.groupby('策略')[['放行比例', '放行比例_全正常批', '放行比例_含异常批', '与振幅判决一致率', '段内放行比例', '段内m漂移_通道中位数',
                         '段末四分段超验证99比例', '段末四分段E非零比例']].mean().reindex(POL).round(3).to_string())

print('\n== 计时（秒）与参数量')
tc = [c for c in St.columns if c.startswith('计时_')]
print(St.groupby(['策略', '骨干'])[tc + ['参数量']].mean().round(2).to_string())
