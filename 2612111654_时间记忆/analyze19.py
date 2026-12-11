"""Step 19 汇总：python analyze19.py <stage> > summary_<stage>.txt
screen：20 个固定任务（GECCO、PUMP、SMD machine-1-1、PSM、SWaT × 四骨干）种子 0，单位 = 任务；现场集种子 0 作补充。
full  ：公开集全部实体三种子，单位 = （集, 实体, 种子），骨干平均；现场集三种子作补充。主口径：公开集、严格因果。"""
import sys, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ST = sys.argv[1] if len(sys.argv) > 1 else 'screen'
HERE = os.path.dirname(os.path.abspath(__file__))
S16 = '/data/datasets/zpz/warehouse/TSA/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv'
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']; BR = ['K0', 'K1a', 'K1b', 'K2', 'K3']; BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']; MF = ['macro_AUROC', 'macro_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 80); pd.set_option('display.max_rows', 900)
_r = lambda n: (lambda d: d[d['阶段'] == ST].drop(columns=['阶段']))(pd.read_csv(f'{HERE}/{n}.csv', low_memory=False))
M = _r('逐任务指标'); G = _r('段响应'); _B = _r('批次诊断')
P = _B[_B['表'] == '批位置'].dropna(axis=1, how='all'); Z = _B[_B['表'] == '批起点敏感性'].dropna(axis=1, how='all')
P = P.astype({'批内位置档': int}); Z = Z.astype({'平移': int})
M['集合'] = np.where(M['集'].isin(PUB), '公开', '现场'); G['集合'] = np.where(G['集'].isin(PUB), '公开', '现场')
rng = np.random.default_rng(0)
UNIT = ['集', '实体', '种子', '骨干'] if ST == 'screen' else ['集', '实体', '种子']


def stat(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x):
        return {}
    bs = rng.choice(x, (4000, len(x))).mean(1); nz = x[np.abs(x) > 1e-12]
    return dict(单位=len(x), 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                CI低=np.quantile(bs, .025), CI高=np.quantile(bs, .975), p=wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan)


print(f'#### 0. 核对（{ST}）')
c = ['vlo_recompute_err', 'vhi_recompute_err', 'K0_vs_export_val', 'K0_vs_export_test', 'K0_score_vs_export']
print(M[c].max().to_string())
print('K3 判决阈值标定：源域实际拒绝率 vs 原 G2 验证拒绝率（按集）')
print(M[M.alpha == 1.0].groupby(['集合', '集'])[['源域拒绝率_K3', '原G2验证拒绝率'] + [f'验证拒绝率_{b}' for b in BR] + [f'验证释放率_{b}' for b in BR]].mean().round(4).to_string())

print('\n#### 1. 公开集绝对指标（α=1；F1 另给三个 α 平均）')
X = M[M['集合'] == '公开']
mets = ['win_AUPRC', 'win_AP', 'pt_VUS-PR', 'pt_AUC-ROC', '召回_FPR1', '召回_FPR5', '测试正常拒绝率', '测试正常释放率', '测试异常释放率']
a1 = X[X.alpha == 1.0]
t = a1.groupby(['集', '种子', '分支'])[mets].mean().groupby(['集', '分支']).mean()
print(t.unstack('分支').round(4).to_string())
f1 = X.groupby(['集', '种子', '分支'])['pt_F1@alpha'].mean().groupby(['集', '分支']).mean().unstack('分支')
print('-- F1@α（三个 α 平均）'); print(f1.round(4).to_string()); print(f1.mean().round(4).to_string())
print('-- 五集平均'); print(t.groupby('分支').mean().round(4).to_string())
print('-- 按骨干（集平均）'); print(a1.groupby(['骨干', '集', '分支'])[['win_AUPRC', 'win_AP', 'pt_VUS-PR']].mean().groupby(['骨干', '分支']).mean().unstack('分支').round(4).to_string())

print('\n#### 2. 配对效应 Kx − K0（单位：' + '×'.join(UNIT) + '）')
rows = []
for met in ['win_AUPRC', 'win_AP', 'pt_VUS-PR', 'pt_AUC-ROC', 'pt_F1@alpha', '召回_FPR1', '召回_FPR5']:
    x = X if met == 'pt_F1@alpha' else a1
    u = x.groupby(UNIT + ['分支'])[met].mean().unstack('分支')
    for b in BR[1:]:
        v = u[b] - u['K0']
        rows.append(dict(指标=met, 对比=f'{b}−K0', 集='全部', **stat(v)))
        for ds, g in v.groupby(level='集'):
            rows.append(dict(指标=met, 对比=f'{b}−K0', 集=ds, **stat(g)))
    for a_, b_ in (('K3', 'K2'), ('K3', 'K1b'), ('K1b', 'K1a')):
        v = u[a_] - u[b_]; rows.append(dict(指标=met, 对比=f'{a_}−{b_}', 集='全部', **stat(v)))
R = pd.DataFrame(rows); print(R[R['集'] == '全部'].round(4).to_string(index=False))
print('-- 按集（AUPRC、AP、VUS-PR）'); print(R[(R['集'] != '全部') & R['指标'].isin(['win_AUPRC', 'win_AP', 'pt_VUS-PR'])].round(4).to_string(index=False))

print('\n#### 3. 段响应（起始 16 点；持续异常 ≥128 点的末 64 点）')
g = G[G['集合'] == '公开']
oc = [f'{k}_{b}' for k in ('检出', '起始检出', '起始释放') for b in BR]; tc = [f'{k}_{b}' for k in ('末段检出率', '末段释放') for b in BR]
print(g.groupby('集')[oc].mean().round(4).to_string()); print(g[oc].mean().round(4).to_string())
gl = g.dropna(subset=['末段检出率_K0']); print(f'-- 持续异常段数 {len(gl)}'); print(gl.groupby('集')[tc].mean().round(4).to_string()); print(gl[tc].mean().round(4).to_string())
for b in BR[1:]:
    print(f'起始检出 {b}−K0（段级）', {k: round(v, 4) if isinstance(v, float) else v for k, v in stat((g[f"起始检出_{b}"] - g["起始检出_K0"]).to_numpy()).items()},
          '| 末段检出率', {k: round(v, 4) if isinstance(v, float) else v for k, v in stat((gl[f"末段检出率_{b}"] - gl["末段检出率_K0"]).to_numpy()).items()})

print('\n#### 4. 评分批内位置（每档 32 窗）上的拒绝率与证据释放率（公开集，测试流）')
pp = P.groupby(['分支', '标签', '批内位置档'])[['拒绝率', '释放率']].mean().unstack('批内位置档')
print(pp.round(4).to_string())

print('\n#### 5. 批起点敏感性（K0 虚拟批平移；固定适配状态与振幅序列）')
print(Z.groupby(['集', '平移'])[['授权翻转单元比', '分数改变窗口比', '异常窗翻转比', '正常窗翻转比']].mean().round(4).to_string())
Z['AUPRC变化'] = Z['AUPRC'] - Z['AUPRC_原']
print(Z.groupby(['集', '骨干'])['AUPRC变化'].agg(['min', 'max']).round(4).to_string())
print('K1a/K1b/K2/K3 的统计量不含批参数（局部片段或跨批滚动窗），在固定区间下对批起点平移严格不变。')

print('\n#### 6. 与四基线的格子计数（严格轨道，公开）')
s16 = pd.read_csv(S16, low_memory=False); s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
keys = X[['集', '实体', '骨干', '种子']].drop_duplicates()
b = s16.merge(keys, on=['集', '实体', '骨干', '种子'])
d = pd.concat([b, X.rename(columns={'分支': '方法'})], ignore_index=True)
gm = d.groupby(['方法', '集', '骨干', 'alpha', '种子'])[MP].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
best = pd.concat([gm.xs(x, level='方法') for x in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
rows = []; blk = {}
for br in BR:
    A = gm.xs(br, level='方法').reindex(best.index); w = A[MP] > best[MP]
    rows.append(dict(分支=br, 格数=int(w.size), 赢=int(w.values.sum()), **{f'赢_{k}': int(w[k].sum()) for k in MP})); blk[br] = w.sum(1).groupby(level=[0, 1]).sum()
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(blk).to_string())

print('\n#### 7. 现场集（补充，不作否决）')
F = M[(M['集合'] == '现场') & (M.alpha == 1.0)]
if len(F):
    print(F.groupby(['集', '种子', '分支'])[['macro_AUPRC', 'macro_AP', 'pt_VUS-PR', 'macro_AUROC', 'pt_F1@alpha', '测试正常拒绝率', '测试正常释放率']].mean().groupby('分支').mean().round(4).to_string())
    u = F.groupby(['集', '种子', '分支'])['macro_AP'].mean().unstack('分支')
    for b in BR[1:]:
        print(f'macro_AP {b}−K0', {k: round(v, 4) if isinstance(v, float) else v for k, v in stat(u[b] - u['K0']).items()})
    gf = G[G['集合'] == '现场']; print(gf[[f'起始检出_{b}' for b in BR] + [f'起始释放_{b}' for b in BR]].mean().round(4).to_string())
