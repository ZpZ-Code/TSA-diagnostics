"""Step 18 汇总：python analyze18.py > summary.txt
输入：本目录 逐运行指标.csv、异常起始响应.csv（evidence18.py）；Step 16 严格轨道的基线逐运行指标（只用 NoTTA / M2N2 / CANDI / TAFAS 行）。
单位：（集, 实体, 种子），骨干取平均；按骨干的表单独给出。主口径：公开集、严格因果。"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
S16 = '/data/datasets/zpz/warehouse/TSA/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv'
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']; BR = ['J0', 'J1', 'J2', 'J3', 'J4']; BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']; MF = ['macro_AUROC', 'macro_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 900)
D = pd.read_csv(f'{HERE}/逐运行指标.csv'); O = pd.read_csv(f'{HERE}/异常起始响应.csv')
D['集合'] = np.where(D['集'].isin(PUB), '公开', '现场'); O['集合'] = np.where(O['集'].isin(PUB), '公开', '现场')
DG = D[D['分支'] == '诊断']; M = D[D['分支'].isin(BR)]
rng = np.random.default_rng(0)


def stat(x):
    x = np.asarray(x); bs = rng.choice(x, (4000, len(x))).mean(1); nz = x[np.abs(x) > 1e-12]
    return dict(单位=len(x), 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                CI低=np.quantile(bs, .025), CI高=np.quantile(bs, .975), p=wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan)


def paired(data, met, a, b, alpha=1.0, by=('集合', '集', '实体', '种子')):
    x = data[data.alpha == alpha] if alpha is not None else data
    u = x.groupby(list(by) + ['分支'])[met].mean().unstack('分支')
    return (u[a] - u[b]).dropna()


CON = {'J3−J2（连续联合 vs 整体标定）': ('J3', 'J2'), 'J4−J3（局部振幅 vs 前缀）': ('J4', 'J3'), 'J2−J1（标定后的原水平证据）': ('J2', 'J1'),
       'J3−J1': ('J3', 'J1'), 'J4−J1': ('J4', 'J1'), 'J1−J0（残差标定，去掉 E）': ('J1', 'J0'), 'J2−J0（单纯标定）': ('J2', 'J0'),
       'J3−J0': ('J3', 'J0'), 'J4−J0': ('J4', 'J0')}


def con_table(mets, data=M):
    rows = []
    for met in mets:
        for lab, (a, b) in CON.items():
            for al in ((1.0,) if not met.startswith('pt_F1') else (0.5, 1.0, 5.0)):
                v = paired(data, met, a, b, al)
                for st, g in v.groupby(level='集合'):
                    rows.append(dict(指标=met, alpha=al, 对比=lab, 集合=st, 集='全部', **stat(g)))
                    for ds, h in g.groupby(level='集'):
                        rows.append(dict(指标=met, alpha=al, 对比=lab, 集合=st, 集=ds, **stat(h)))
    return pd.DataFrame(rows)


print('#### 0. 核对')
print('G2 前缀口径重算与原 ã 的不一致比例（应为 0）：', DG[['G2重算不一致比_验证', 'G2重算不一致比_测试']].max().to_dict())
import glob, json
ck = pd.DataFrame([json.load(open(f)) for f in glob.glob('/data/datasets/zpz/warehouse/TSA/results/A1/B5_19_evid/*/*/seed*/*/check.json')])
print('导出核对（重建 vs 运行分数的最大绝对差；运行 vs B5_14 存档的最大相对差），按骨干：')
print(ck.groupby('backbone')[['recon_vs_run_test', 'run_vs_B5_14_maxrel']].max().to_string(), '\n运行数', len(ck), ' 严格 TimesNet', int(ck.strict_timesnet.sum()))

print('\n#### 1. 绝对指标（α=1；F1 为 α=1；骨干平均、集内单位平均）')
for st, mets in (('公开', ['win_AUPRC', 'pt_VUS-PR', 'pt_AUC-ROC', 'pt_F1@alpha', '召回_FPR1', '召回_FPR5', '头部1误报']),
                 ('现场', ['macro_AUPRC', 'pt_VUS-PR', 'macro_AUROC', 'pt_F1@alpha', '召回_FPR1', '召回_FPR5', '头部1误报'])):
    x = M[(M['集合'] == st) & (M.alpha == 1.0)]
    t = x.groupby(['集', '种子', '分支'])[mets].mean().groupby(['集', '分支']).mean()
    print(f'== {st}：按集'); print(t.unstack('分支').round(4).to_string())
    print(f'== {st}：集平均'); print(t.groupby('分支').mean().round(4).to_string())
    print(f'== {st}：按骨干（集平均）'); print(x.groupby(['骨干', '集', '分支'])[mets[:3]].mean().groupby(['骨干', '分支']).mean().unstack('分支').round(4).to_string())

print('\n#### 2. 单位级配对效应')
CT = con_table(['win_AUPRC', 'pt_VUS-PR', 'pt_AUC-ROC', 'pt_F1@alpha', '召回_FPR1', '头部1误报', 'macro_AUPRC'])
CT = CT[~((CT['集合'] == '公开') & (CT['指标'] == 'macro_AUPRC')) & ~((CT['集合'] == '现场') & (CT['指标'] == 'win_AUPRC'))]
print(CT[CT['集'] == '全部'].round(4).to_string(index=False))
print('-- 按集（AUPRC / VUS-PR / 头部误报）')
print(CT[(CT['集'] != '全部') & CT['指标'].isin(['win_AUPRC', 'macro_AUPRC', 'pt_VUS-PR', '头部1误报']) & CT['对比'].str.match('J3−J2|J4−J3|J2−J0|J3−J0|J4−J0|J1−J0')].round(4).to_string(index=False))
print('-- 按骨干（公开，win_AUPRC，单位=集×实体×种子 内的该骨干运行）')
rows = []
for bb, g in M[M['集合'] == '公开'].groupby('骨干'):
    for lab, (a, b) in CON.items():
        v = paired(g, 'win_AUPRC', a, b); rows.append(dict(骨干=bb, 对比=lab, **stat(v)))
print(pd.DataFrame(rows).round(4).to_string(index=False))

print('\n#### 3. 异常起始响应（起始窗 = 窗口末点落在段内前 16 点的窗口；α=1 各自阈值）')
oc = [c for c in O.columns if c.startswith(('起始水平证据释放比_', '起始检出_', '检出_'))]
for st in ('公开', '现场'):
    x = O[O['集合'] == st]
    print(f'== {st} 全部段（{len(x)}）'); print(x[oc].mean().round(4).to_string())
    print(x.groupby('集')[oc].mean().round(4).to_string())
    dl = x[[f'延迟_{b}' for b in BR]]; print('延迟中位（窗口，检出段）', dl.median().round(2).to_dict())
    print('起始检出 J4 − J3 配对（段级）：', stat((x['起始检出_J4'] - x['起始检出_J3']).to_numpy()))
    print('起始水平证据释放 J4 − J3 配对（段级）：', stat((x['起始水平证据释放比_J4'] - x['起始水平证据释放比_J3']).to_numpy()))
F = O[O['集合'] == '现场']
print('== 现场 按类型'); print(F.groupby('类型')[oc].mean().round(4).to_string())
P = O[O['集合'] == '公开'].copy(); P['长度档'] = pd.cut(P['长度'], [0, 10, 50, 200, 10 ** 7], labels=['≤10', '11–50', '51–200', '>200'])
print('== 公开 按长度档'); print(P.groupby('长度档', observed=True)[oc].mean().round(4).to_string())

print('\n#### 4. 证据覆盖与尾部饱和（诊断行；公开：窗口内通道单元；现场：逐通道单元）')
dc = [c for c in DG.columns if c.startswith(('饱和_', '非零_'))]
print(DG.groupby(['集合', '集'])[dc].mean().round(4).T.to_string())
cov = M[M.alpha == 1.0].groupby(['集合', '集', '分支'])[['水平证据覆盖_正常', '水平证据覆盖_异常', '自身阈值误报率', '自身阈值检出率']].mean().unstack('分支')
print('-- 水平类证据覆盖率与自身阈值告警'); print(cov.round(4).to_string())

print('\n#### 5. 与四基线的格子计数（严格轨道；公开为主口径，现场辅助）')
s16 = pd.read_csv(S16, low_memory=False); s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
mine = M.rename(columns={'分支': '方法'})
for st, mets, sets in (('公开', MP, PUB), ('现场', MF, None)):
    b = s16[s16['集'].isin(PUB)] if st == '公开' else s16[~s16['集'].isin(PUB)]
    m = mine[mine['集合'] == st]
    d = pd.concat([b, m], ignore_index=True)
    g = d.groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
    best = pd.concat([g.xs(x, level='方法') for x in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
    rows = []; blocks = {}
    for br in BR:
        A = g.xs(br, level='方法').reindex(best.index)
        w = (A[mets] > best[mets])
        rows.append(dict(分支=br, 格数=int(w.size), 赢=int(w.values.sum()), **{f'赢_{k}': int(w[k].sum()) for k in mets}))
        blocks[br] = w.sum(1).groupby(level=[0, 1]).sum()
    print(f'== {st}'); print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(blocks).to_string())

print('\n#### 6. PSM × PatchTST 与 PUMP、SWaT（α=1，三种子均值）')
for ds in ('PSM', 'PUMP', 'SWaT'):
    x = M[(M['集'] == ds) & (M.alpha == 1.0)]
    print(f'== {ds}'); print(x.groupby(['骨干', '分支'])[['win_AUPRC', 'pt_VUS-PR', 'pt_AUC-ROC', 'pt_F1@alpha', '召回_FPR1', '头部1误报']].mean().round(4).to_string())
    b = s16[(s16['集'] == ds) & (s16.alpha == 1.0)].groupby(['骨干', '方法'])[MP].mean().groupby('骨干').max()
    print('-- 最好基线（逐指标取最大，严格）'); print(b.round(4).to_string())
