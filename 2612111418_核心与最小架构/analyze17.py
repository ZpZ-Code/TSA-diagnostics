"""Step 17 汇总：python analyze17.py > summary.txt
输入：本目录 逐运行分解指标.csv、异常段检出.csv（decompose17.py）；Step 16 的 逐运行指标_两轨道.csv（主表四项指标与基线）。
统计单位：（集, 实体, 种子），骨干取平均；按骨干的表单独给出（骨干不是独立样本）。"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
S16 = '/data/datasets/zpz/warehouse/TSA/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv'
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 800)
D = pd.read_csv(f'{HERE}/逐运行分解指标.csv'); G = pd.read_csv(f'{HERE}/异常段检出.csv')
D['集合'] = np.where(D['集'].isin(PUB), '公开', '现场'); G['集合'] = np.where(G['集'].isin(PUB), '公开', '现场')
M = D[~D['成分'].str.startswith('归因')]; A = D[D['成分'].str.startswith('归因')]
rng = np.random.default_rng(0)


def paired(a, b, met='AUPRC', data=M):
    """单位级配对差 a − b（骨干平均）"""
    u = data.groupby(['集合', '集', '实体', '种子', '成分'])[met].mean().unstack('成分')
    return (u[a] - u[b]).dropna()


def stat(v):
    x = v.to_numpy(); bs = rng.choice(x, (4000, len(x))).mean(1); nz = x[np.abs(x) > 1e-12]
    return dict(单位=len(x), 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                CI低=np.quantile(bs, .025), CI高=np.quantile(bs, .975), p=wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan)


def table(pairs, met='AUPRC', by_ds=True):
    rows = []
    for lab, (a, b) in pairs.items():
        v = paired(a, b, met)
        for st, g in v.groupby(level='集合'):
            rows.append(dict(对比=lab, 集合=st, 集='全部', **stat(g)))
            if by_ds:
                for ds, h in g.groupby(level='集'):
                    rows.append(dict(对比=lab, 集合=st, 集=ds, **stat(h)))
    return pd.DataFrame(rows)


print('#### 0. 分解的数值核对（E = P2 − NoTTA ≥ 0，E0 = B5_8 − R14 ≥ 0；相对最小值应只有浮点误差）')
print(A.groupby('集合')[['E_min_rel', 'E0_min_rel', 'E_pos_frac']].describe().round(5).T.to_string())

print('\n#### 1. 梯子：NoTTA →(+水平证据 E) P2 →(+跟随器 offset) P1 →(+保序流学习) B5_14；以及只有残差的 R14、RP1')
print('== 绝对值（AUPRC / AUROC，α 无关；公开为窗口级，现场为逐通道宏平均），按集合 × 集，骨干平均')
order = ['NoTTA', 'P2', 'P1', 'B5_14', 'RP1', 'R14', 'E', 'B5_8', 'E0', 'F1A3', 'F2A2', 'F2A3', 'W1']
for met in ('AUPRC', 'AUROC'):
    t = M.groupby(['集合', '集', '种子', '成分'])[met].mean().groupby(['集合', '集', '成分']).mean().unstack('成分')[order]
    print(f'-- {met}'); print(t.round(4).to_string())
    print(t.groupby(level='集合').mean().round(4).to_string())
print('\n== 按骨干（AUPRC，集内单位平均再对集平均）')
t = M.groupby(['集合', '骨干', '集', '成分'])['AUPRC'].mean().groupby(['集合', '骨干', '成分']).mean().unstack('成分')[order]
print(t.round(4).to_string())

LADDER = {'ΔE（P2−NoTTA）': ('P2', 'NoTTA'), 'Δoffset（P1−P2）': ('P1', 'P2'), 'Δflow（B5_14−P1）': ('B5_14', 'P1'),
          'Δ适配·无E（R14−NoTTA）': ('R14', 'NoTTA'), 'Δoffset·无E（RP1−NoTTA）': ('RP1', 'NoTTA'), 'Δflow·无E（R14−RP1）': ('R14', 'RP1'),
          'E在适配后（B5_14−R14）': ('B5_14', 'R14'), 'B5_14−NoTTA': ('B5_14', 'NoTTA'), 'G2−G0（B5_14−B5_8）': ('B5_14', 'B5_8'),
          '最简候选 R14 − B5_14': ('R14', 'B5_14'), '最简候选 RP1 − B5_14': ('RP1', 'B5_14')}
for met in ('AUPRC', 'AUROC'):
    print(f'\n== 梯子的单位级配对效应（{met}）')
    print(table(LADDER, met).round(4).to_string(index=False))

print('\n#### 2. 授权消融放在同一梯子上（AUPRC 单位级）')
print(table({'B5_14−F1A3': ('B5_14', 'F1A3'), 'B5_14−F2A2': ('B5_14', 'F2A2'), 'B5_14−F2A3': ('B5_14', 'F2A3'), 'F2A3−NoTTA': ('F2A3', 'NoTTA'),
             'F2A3−P1': ('F2A3', 'P1')}, 'AUPRC').round(4).to_string(index=False))

print('\n#### 3. α=1 告警的误报 / 检出与归因（E 致 = 只靠 R14 过不了阈值）')
c = ['误报率', '检出率', '误报中E致', '检出中E致', 'E正窗口占比_正常', 'E正窗口占比_异常']
print(A.groupby(['集合', '集', '成分'])[c].mean().round(4).to_string())
print(A.groupby(['集合', '骨干', '成分'])[c].mean().round(4).to_string())
fa = M[M['成分'].isin(['NoTTA', 'P2', 'P1', 'B5_14', 'B5_8', 'F2A3'])].groupby(['集合', '集', '成分'])[['误报率', '检出率']].mean().unstack('成分')
print('-- 各方法自身阈值（α=1）下的误报率 / 检出率'); print(fa.round(4).to_string())

print('\n#### 4. G2 相对 G0 的损失：按骨干 × 集（AUPRC 单位级，B5_14 − B5_8）')
v = M.groupby(['集合', '集', '骨干', '实体', '种子', '成分'])['AUPRC'].mean().unstack('成分')
g = (v['B5_14'] - v['B5_8']).groupby(['集合', '集', '骨干']).agg(['mean', 'median', lambda x: int((x > 1e-4).sum()), lambda x: int((x < -1e-4).sum())])
g.columns = ['均值', '中位', '正', '负']; print(g.round(4).to_string())
print('-- 主表四项（Step 16 原口径，α=1；F1 为 α=1）B5_14 − B5_8，按集 × 骨干')
s16 = pd.read_csv(S16, low_memory=False); s16 = s16[(s16['轨道'] == '原口径') & (s16.alpha == 1.0) & s16['方法'].isin(['B5_8', 'B5_14'])]
for mets, nm in ((['win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha', 'pt_AUC-ROC'], '公开'), (['macro_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha', 'macro_AUROC'], '现场')):
    x = s16[s16['集'].isin(PUB) == (nm == '公开')]
    u = x.groupby(['集', '骨干', '方法'])[mets].mean().unstack('方法')
    print(nm); print(pd.concat({m: u[m]['B5_14'] - u[m]['B5_8'] for m in mets}, axis=1).round(4).to_string())

print('\n#### 5. 异常段：按长度、水平偏移（公开）与类型、幅度（现场）的检出率（α=1，各自阈值；R14/RP1 用 B5_14 阈值）')
P = G[G['集合'] == '公开'].copy()
P['长度档'] = pd.cut(P['长度'], [0, 10, 50, 200, 10 ** 7], labels=['≤10', '11–50', '51–200', '>200'])
P['水平偏移档'] = pd.cut(P['水平偏移_最大通道'], [-1, 1, 3, 10, 1e9], labels=['<1sd', '1–3sd', '3–10sd', '≥10sd'])
cols = ['检出_NoTTA', '检出_P2', '检出_P1', '检出_B5_14', '检出_B5_8', '检出_R14', '检出_RP1', 'G2豁免而G0未豁免窗比', 'G0豁免而G2未豁免窗比']
for k in ('长度档', '水平偏移档'):
    t = P.groupby([k])[cols].mean(); t['段数'] = P.groupby(k).size(); print(f'-- 公开 按{k}'); print(t.round(3).to_string())
t = P.groupby(['集', '长度档'])[cols].mean(); t['段数'] = P.groupby(['集', '长度档']).size(); print('-- 公开 按集 × 长度档'); print(t.round(3).to_string())
t = P.groupby(['骨干', '水平偏移档'])[['检出_B5_14', '检出_B5_8', '检出_R14']].mean(); print('-- 公开 按骨干 × 水平偏移档'); print(t.round(3).to_string())
F = G[G['集合'] == '现场']
cf = ['检出_NoTTA', '检出_P2', '检出_P1', '检出_B5_14', '检出_B5_8', '检出_R14', '检出_RP1', '检出_F2A3']
for k in (['类型'], ['幅度档'], ['类型', '骨干'], ['集', '类型']):
    t = F.groupby(k)[cf].mean(); t['段数'] = F.groupby(k).size(); print(f'-- 现场 按{"×".join(k)}'); print(t.round(3).to_string())

print('\n#### 6. PSM × PatchTST')
x = M[(M['集'] == 'PSM')]
print(x.pivot_table(index=['骨干', '种子'], columns='成分', values='AUPRC')[order].round(4).to_string())
s = pd.read_csv(S16, low_memory=False); s = s[(s['轨道'] == '原口径') & (s['集'] == 'PSM')]
print('-- 主表四项（三种子均值），PSM 全部方法 × 骨干，α=1')
print(s[s.alpha == 1.0].groupby(['骨干', '方法'])[['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']].mean().round(4).to_string())
print('-- PSM F1@α 三个 α'); print(s.groupby(['骨干', '方法', 'alpha'])['pt_F1@alpha'].mean().unstack('alpha').round(4).to_string())
print(A[A['集'] == 'PSM'].groupby(['骨干', '成分'])[c].mean().round(4).to_string())
p = P[P['集'] == 'PSM']; print('-- PSM 段：按骨干 × 长度档'); print(p.groupby(['骨干', '长度档'])[cols[:7]].mean().round(3).to_string())
