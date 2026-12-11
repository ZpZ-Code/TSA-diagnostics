"""Step 20：K1b 留出种子与统计稳健性复核（只读 Step 19 全量结果与 Step 18 export.npz；不改代码、不跑新实验）。
python verify20.py > summary.txt
层级：数据集（5，固定）> 实体（SMD 28，其余各 1）> 骨干（4，固定）> 种子（3，独立训练的骨干）> 异常段。
独立单元 = 实体簇（集, 实体），共 32 个；骨干、种子、段都不当独立样本。宏平均 = 先簇内（骨干×种子）平均，再集内实体平均，再五集平均。
种子 0 用于 Step 19 初筛（20 任务）；留出 = 种子 1、2（未参与分支选择；但已在 Step 19 全量汇总里被看到过）。"""
import os, itertools
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
S19 = '/data/datasets/zpz/warehouse/TSA/诊断/2612111654_时间记忆'
S16 = '/data/datasets/zpz/warehouse/TSA/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv'
EV = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_19_evid'
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']; BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']; BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
HO, ALL = (1, 2), (0, 1, 2)
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
METS = ['win_AUPRC', 'pt_VUS-PR', 'win_AP', 'pt_AUC-ROC', 'pt_F1@alpha', '召回_FPR1', '召回_FPR5']
FMETS = ['macro_AP', 'pt_VUS-PR', 'macro_AUPRC', 'macro_AUROC', 'pt_F1@alpha']
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
rng = np.random.default_rng(20)
TESTS = []                                                       # 所有检验 → 检验汇总.csv

M = pd.read_csv(f'{S19}/逐任务指标.csv', low_memory=False); M = M[M['阶段'] == 'full']
G = pd.read_csv(f'{S19}/段响应.csv', low_memory=False); G = G[G['阶段'] == 'full']
BD = pd.read_csv(f'{S19}/批次诊断.csv', low_memory=False); BD = BD[BD['阶段'] == 'full']
K = ['集', '实体', '骨干', '种子']


def wide(df, mets):
    a1 = df[df.alpha == 1.0].set_index(K + ['分支'])[[m for m in mets if m != 'pt_F1@alpha']]
    f1 = df.groupby(K + ['分支'])['pt_F1@alpha'].mean()            # F1 取三个 α 平均
    return a1.join(f1)


WP = wide(M[M['集'].isin(PUB)], METS); WF = wide(M[~M['集'].isin(PUB)], FMETS)
FSETS = sorted(M.loc[~M['集'].isin(PUB), '集'].unique())


def delta(W, met, b, a='K0'):
    return W.xs(b, level='分支')[met] - W.xs(a, level='分支')[met]


def sel(d, seeds, bbs=None):
    k = d.index.get_level_values('种子').isin(seeds)
    if bbs is not None:
        k &= d.index.get_level_values('骨干').isin(bbs)
    return d[k]


def hier(d):
    """运行级 Series → (宏, 集级, 簇级)"""
    cl = d.groupby(['集', '实体']).mean(); ds = cl.groupby('集').mean()
    return ds.mean(), ds, cl


def flip_weighted(cl, n=200000):
    """簇级符号翻转，统计量 = 数据集加权宏平均（每集权 1/5，集内实体均分）。双侧。"""
    cnt = cl.groupby('集').transform('size'); nd = cl.index.get_level_values('集').nunique()
    v = (cl / cnt / nd).to_numpy(); T = v.sum()
    if len(v) <= 20:
        s = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
        return float((np.abs(s @ v) >= abs(T) - 1e-14).mean())
    hits = 0
    for _ in range(n // 20000):
        s = rng.choice([-1.0, 1.0], (20000, len(v))); hits += (np.abs(s @ v) >= abs(T) - 1e-14).sum()
    return float((hits + 1) / (n + 1))


def flip_exact(x):
    x = np.asarray(x, float); n = len(x)
    s = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    return float((np.abs(s @ x / n) >= abs(x.mean()) - 1e-14).mean())


def boot_fixed(d, seeds, B=10000):
    """固定数据集框架：集内重抽实体（簇），簇内重抽种子；骨干固定平均。→ 宏平均的 95% 区间"""
    out = np.zeros(B); nds = d.index.get_level_values('集').nunique()
    for ds, g in d.groupby(level='集'):
        arr = g.groupby(['实体', '种子']).mean().unstack('种子')[list(seeds)].to_numpy()
        E, S = arr.shape
        ie = rng.integers(0, E, (B, E)); isd = rng.integers(0, S, (B, E, S))
        out += arr[ie[:, :, None], isd].mean((1, 2)) / nds
    return np.quantile(out, [.025, .975])


def full_test(name, d, seeds, fam, baseline=None, extra=None):
    """一个对比的完整分层检验，结果进 TESTS"""
    d = sel(d, seeds); mac, ds, cl = hier(d)
    tci = stats.t.interval(.95, len(ds) - 1, loc=ds.mean(), scale=ds.std(ddof=1) / np.sqrt(len(ds))) if len(ds) > 1 else (np.nan, np.nan)
    bl = d.groupby(['集', '骨干']).mean()                           # 集×骨干块（同集共享数据，偏乐观，仅作效应量）
    r = dict(族=fam, 检验=name, 种子=''.join(map(str, seeds)), 宏差=mac,
             相对差=(mac / baseline if baseline else np.nan),
             固定集CI低=np.nan, 固定集CI高=np.nan, 随机集t_CI低=tci[0], 随机集t_CI高=tci[1],
             集正=int((ds > 1e-4).sum()), 集负=int((ds < -1e-4).sum()), 集数=len(ds),
             集符号检验p=float(stats.binomtest(int((ds > 0).sum()), len(ds)).pvalue) if len(ds) else np.nan,
             集t检验p=float(stats.ttest_1samp(ds, 0).pvalue) if len(ds) > 2 else np.nan,
             簇数=len(cl), 簇正=int((cl > 1e-4).sum()), 簇负=int((cl < -1e-4).sum()),
             簇翻转p_集加权=flip_weighted(cl) if len(cl) > 1 else np.nan,
             簇Wilcoxon_p=(stats.wilcoxon(cl[np.abs(cl) > 1e-12]).pvalue if (np.abs(cl) > 1e-12).sum() >= 6 else np.nan),
             块数=len(bl), 块正=int((bl > 1e-4).sum()), 块负=int((bl < -1e-4).sum()), 块dz=float(bl.mean() / bl.std(ddof=1)) if len(bl) > 2 else np.nan)
    if len(cl) > 1:
        lo, hi = boot_fixed(d, seeds); r.update(固定集CI低=lo, 固定集CI高=hi)
    if extra:
        r.update(extra)
    TESTS.append(r)
    return r


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return adj


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); q = p[o] * m / np.arange(1, m + 1)
    adj = np.empty(m); adj[o] = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1]); return adj


def show(rows, cols=None):
    df = pd.DataFrame(rows); print(df[cols].round(4).to_string(index=False) if cols else df.round(4).to_string(index=False))


COLS = ['检验', '种子', '宏差', '相对差', '固定集CI低', '固定集CI高', '随机集t_CI低', '随机集t_CI高', '集正', '集负', '集符号检验p', '簇正', '簇负', '簇翻转p_集加权', '簇Wilcoxon_p', '块正', '块负', '块dz']
RUNROWS = []

# ================= 0. 种子到底改变了什么 =================
print('#### 0. 授权 a、水平证据 dl²、在线区间是否随种子/骨干变化（逐位比较 export.npz，公开集全部运行）')
inv = []
for ds in PUB:
    for ent in sorted(os.listdir(f'{EV}/{ds}/MLP/seed0')):
        for grp in (('MLP', 'TIMESNET'), ('PATCHTST', 'ITRANSFORMER')):
            r0 = np.load(f'{EV}/{ds}/{grp[0]}/seed0/{ent}/export.npz'); ra, rd, rv = r0['test_a'], r0['test_dl2'], r0['test_vlo']
            for bb in grp:
                for sd in ALL:
                    z = np.load(f'{EV}/{ds}/{bb}/seed{sd}/{ent}/export.npz')
                    inv.append(dict(集=ds, 窗长组='10' if grp[0] == 'MLP' else '100', a相同=bool(np.array_equal(z['test_a'], ra)),
                                    dl2相同=bool(np.array_equal(z['test_dl2'], rd)), 区间相同=bool(np.array_equal(z['test_vlo'], rv))))
INV = pd.DataFrame(inv); print(INV.groupby(['集', '窗长组'])[['a相同', 'dl2相同', '区间相同']].mean().to_string())
print('→ 同一窗长组内，K0/K1b 的授权、dl² 与区间在三种子、两骨干间逐位相同；K1b−K0 的分数差 (a_K0 − a_K1b)·dl² 与种子无关，种子只改变骨干残差 R。')

# ================= 1. 留出种子：K1b − K0（主）、K1b − K1a（次） =================
print('#### 1. 留出种子验证（公开集，严格因果；单位见文件头）')
k0mac = {}
for met in METS:
    k0mac[met] = hier(sel(WP.xs('K0', level='分支')[met], HO))[0]
for comp, ref, fam in (('K1b−K0', 'K0', '主'), ('K1b−K1a', 'K1a', '次')):
    rows = []
    for met in METS:
        d = delta(WP, met, 'K1b', ref); RUNROWS.append(d.rename(f'{met}|{comp}'))
        f = fam if met in ('win_AUPRC', 'pt_VUS-PR') else '稳健性'
        for seeds in ((0,), (1,), (2,), HO, ALL):
            r = full_test(f'{met} {comp}', d, seeds, f if seeds == HO else '描述', k0mac[met]); rows.append(r)
    print(f'-- {comp}'); show(rows, COLS)

print('\n-- 参照：种子噪声（K0 同一实体×骨干跨三种子的标准差，按层级宏平均）与 K0 宏指标逐种子值')
for met in ('win_AUPRC', 'pt_VUS-PR'):
    k0 = WP.xs('K0', level='分支')[met]
    sd = k0.groupby(['集', '实体', '骨干']).std(ddof=1).groupby(['集', '实体']).mean().groupby('集').mean()
    per = {s: hier(sel(k0, (s,)))[0] for s in ALL}
    print(f'{met}: 种子SD（宏）={sd.mean():.4f}  逐集={sd.round(4).to_dict()}  K0 宏值逐种子={ {k: round(v, 4) for k, v in per.items()} }')

# ================= 2. 跨数据集与骨干 =================
print('\n#### 2. 跨数据集 × 骨干稳定性（逐种子差值；宏 = 集内实体平均）')
for met in ('win_AUPRC', 'pt_VUS-PR', 'win_AP'):
    d = delta(WP, met, 'K1b')
    t = d.groupby(['集', '骨干', '种子']).mean().unstack('种子')
    t['留出均值'] = t[[1, 2]].mean(1); t['两留出同正'] = (t[1] > 0) & (t[2] > 0); t['两留出同负'] = (t[1] < 0) & (t[2] < 0)
    print(f'-- {met}  K1b−K0（集×骨干×种子）'); print(t.round(4).to_string())
    print('  两留出种子同正块数', int(t['两留出同正'].sum()), '/ 20；同负', int(t['两留出同负'].sum()))
    ds_seed = d.groupby(['集', '实体', '种子']).mean().groupby(['集', '种子']).mean().unstack('种子')
    print('-- 按集（骨干平均）'); print(ds_seed.round(4).to_string())
    bb_seed = pd.DataFrame({s: hier(sel(d, (s,)))[0] for s in ALL}, index=['宏']).T
    print('-- 按骨干（集宏平均）'); print(pd.DataFrame({bb: {s: hier(sel(d, (s,), [bb]))[0] for s in ALL} for bb in BBS}).round(4).to_string())

print('\n-- 次族检验：按数据集（留出种子 1、2）')
for met in ('win_AUPRC', 'pt_VUS-PR'):
    d = sel(delta(WP, met, 'K1b'), HO)
    for ds in PUB:
        x = d[d.index.get_level_values('集') == ds]
        if ds == 'SMD':
            cl = x.groupby('实体').mean()
            TESTS.append(dict(族='次', 检验=f'{met} K1b−K0 @SMD', 种子='12', 宏差=cl.mean(), 簇数=len(cl), 簇正=int((cl > 1e-4).sum()), 簇负=int((cl < -1e-4).sum()),
                              簇翻转p_集加权=flip_weighted(cl.rename(index=lambda e: e).to_frame().assign(集='SMD').set_index('集', append=True).iloc[:, 0].swaplevel()),
                              簇Wilcoxon_p=stats.wilcoxon(cl[np.abs(cl) > 1e-12]).pvalue, 备注='28 实体簇'))
        else:
            TESTS.append(dict(族='次', 检验=f'{met} K1b−K0 @{ds}', 种子='12', 宏差=x.mean(), 块正=int((x > 1e-4).sum()), 块负=int((x < -1e-4).sum()),
                              运行翻转p_条件=flip_exact(x.to_numpy()), 备注='单实体：仅 4 骨干×2 种子的运行间变异（条件于该数据，非独立样本）'))
    for bb in BBS:
        full_test(f'{met} K1b−K0 @{bb}', sel(d, HO, [bb]), HO, '次', None)

print('\n-- K1b−K1a 按集（留出种子，骨干平均）')
for met in ('win_AUPRC', 'pt_VUS-PR'):
    print(met, hier(sel(delta(WP, met, 'K1b', 'K1a'), HO))[1].round(4).to_dict())
print('\n-- 留一数据集（留出种子）：去掉某集后的宏差')
for met in ('win_AUPRC', 'pt_VUS-PR'):
    _, ds, _ = hier(sel(delta(WP, met, 'K1b'), HO))
    print(met, {k: round(ds.drop(k).mean(), 4) for k in PUB})

# ================= 2b. 格子计数（逐种子） =================
print('\n#### 2b. 与四基线的格子计数（严格轨道；逐种子各自比同种子基线）')
s16 = pd.read_csv(S16, low_memory=False); s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
X = M[M['集'].isin(PUB)]
keys = X[K].drop_duplicates(); b = s16.merge(keys, on=K)
dd = pd.concat([b, X.rename(columns={'分支': '方法'})], ignore_index=True)
cnt = []
for seeds in ((0,), (1,), (2,), ALL):
    gm = dd[dd['种子'].isin(seeds)].groupby(['方法', '集', '骨干', 'alpha', '种子'])[MP].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
    best = pd.concat([gm.xs(x, level='方法') for x in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
    row = dict(种子=''.join(map(str, seeds)))
    for br in ('K0', 'K1a', 'K1b'):
        w = gm.xs(br, level='方法').reindex(best.index)[MP] > best[MP]; row[br] = int(w.values.sum())
        if br == 'K1b':
            w0 = gm.xs('K0', level='方法').reindex(best.index)[MP] > best[MP]
            row['K1b得'] = int((w & ~w0).values.sum()); row['K1b失'] = int((~w & w0).values.sum())
            blk = (w.sum(1) - w0.sum(1)).groupby(level=[0]).sum(); row.update({f'Δ{k}': int(v) for k, v in blk.items()})
    cnt.append(row)
print(pd.DataFrame(cnt).to_string(index=False))

# ================= 3. 多重比较 =================
# （在第 4、6 节补完次族后统一校正，见文末）

# ================= 4. 异常时间响应 =================
print('\n#### 4. 异常时间响应（各分支自身 α=1 验证阈值；段 → 运行 → 簇 → 集 → 宏）')
GP = G[G['集'].isin(PUB)].copy()
segrows = []
for nm, col, long_ in (('起始检出', '起始检出', False), ('任意检出', '检出', False), ('起始释放', '起始释放', False), ('末段检出率', '末段检出率', True), ('末段释放', '末段释放', True)):
    g = GP.dropna(subset=[f'{col}_K0']) if long_ else GP
    for comp, ref in (('K1b−K0', 'K0'), ('K1b−K1a', 'K1a')):
        d = (g[f'{col}_K1b'] - g[f'{col}_{ref}']).groupby([g[k] for k in K]).mean()
        RUNROWS.append(d.rename(f'段:{nm}|{comp}'))
        if comp == 'K1b−K0':
            for seeds in ((0,), (1,), (2,), HO):
                r = full_test(f'{nm} {comp}', d, seeds, '次' if (seeds == HO and nm in ('起始检出', '末段检出率')) else '描述')
                k0v = hier(sel((g[f'{col}_K0']).groupby([g[k] for k in K]).mean(), seeds))[0]; r['相对差'] = r['宏差'] / k0v if k0v else np.nan
                segrows.append(r)
            t = d.groupby(['集', '实体', '种子']).mean().groupby(['集', '种子']).mean().unstack('种子')
            print(f'-- {nm} K1b−K0 按集×种子（段数：{"仅 ≥128 点的持续异常" if long_ else "全部段"}）'); print(t.round(4).to_string())
            tb = d.groupby(['骨干', '种子']).mean().unstack('种子'); print('   按骨干×种子（运行平均，非宏）'); print(tb.round(4).to_string())
show(segrows, COLS)
for nm, col, long_ in (('起始检出', '起始检出', False), ('末段检出率', '末段检出率', True)):
    g = GP.dropna(subset=[f'{col}_K0']) if long_ else GP
    d = sel((g[f'{col}_K1b'] - g[f'{col}_K0']).groupby([g[k] for k in K]).mean(), HO); _, dsv, _ = hier(d)
    print(f'留一数据集 {nm}（留出种子）', {k: round(dsv.drop(k).mean(), 4) for k in dsv.index}, '| 集级中位', round(dsv.median(), 4))
    # 段级加权（Step 19 口径）对照
    gg = g[g['种子'].isin(HO)]; print(f'   段等权平均（Step 19 口径）{nm} K0={gg[f"{col}_K0"].mean():.4f} K1b={gg[f"{col}_K1b"].mean():.4f} 差={(gg[f"{col}_K1b"] - gg[f"{col}_K0"]).mean():.4f}')
print('-- 对照：阈值无关的召回（测试 FPR 固定）K1b−K0 见第 1 节 召回_FPR1/召回_FPR5')

# ================= 5. 批次边界 =================
print('\n#### 5. 批次边界机制')
Z = BD[BD['表'] == '批起点敏感性'].dropna(axis=1, how='all').copy(); Z['平移'] = Z['平移'].astype(int); Z['ΔAUPRC'] = Z['AUPRC'] - Z['AUPRC_原']
zz = Z.groupby(['集', '种子'])[['授权翻转单元比', '分数改变窗口比', '正常窗翻转比', '异常窗翻转比']].mean().unstack('种子')
print('-- K0 虚拟批起点平移（64/128/192 平均）：翻转比例按集×种子'); print(zz.round(4).to_string())
za = Z.groupby(['集', '种子'])['ΔAUPRC'].agg(['min', 'max', lambda v: np.abs(v).mean()]).rename(columns={'<lambda_0>': '平均|Δ|'}).unstack('种子')
print('-- 平移引起的 AUPRC 变化（运行级）'); print(za.round(4).to_string())
P = BD[BD['表'] == '批位置'].dropna(axis=1, how='all').copy(); P['批内位置档'] = P['批内位置档'].astype(int)
P = P[P['集'].isin(PUB) & (P['标签'] == '正常') & P['分支'].isin(['K0', 'K1a', 'K1b'])]
prof = P.groupby(['分支', '种子', '集', '实体', '批内位置档'])['拒绝率'].mean().groupby(['分支', '种子', '集', '批内位置档']).mean().groupby(['分支', '种子', '批内位置档']).mean().unstack('批内位置档')
prof['首/末'] = prof[0] / prof[7]; prof['斜率/档'] = [np.polyfit(np.arange(8), r[list(range(8))].to_numpy(float), 1)[0] for _, r in prof.iterrows()]
print('-- 测试正常窗口的拒绝率随评分批内位置（每档 32 窗；层级宏平均）'); print(prof.round(4).to_string())
pds = P.groupby(['分支', '种子', '集', '实体', '批内位置档'])['拒绝率'].mean().groupby(['分支', '种子', '集', '批内位置档']).mean().unstack('批内位置档')
pds['首/末'] = pds[0] / pds[7]
print('-- 按集：首档/末档拒绝率比（K0 vs K1b）'); print(pds['首/末'].unstack('集').round(2).to_string())

# K1b 区间仍继承的在线扩展（按真实批更新的状态量）
exp = []
for ds in PUB:
    for bb in BBS:
        for s in ALL:
            for ent in sorted(os.listdir(f'{EV}/{ds}/{bb}/seed{s}')):
                f = f'{EV}/{ds}/{bb}/seed{s}/{ent}/export.npz'
                if not os.path.exists(f):
                    continue
                z = np.load(f); v_lo, v_hi = z['val_vlo'][0], z['val_vhi'][0]; w = z['test_bsz']
                dlo = np.maximum(v_lo - z['test_vlo'], 0); dhi = np.maximum(z['test_vhi'] - v_hi, 0)
                nz = ((dlo > 0) | (dhi > 0)); exp.append(dict(集=ds, 实体=ent, 骨干=bb, 种子=s, 扩展单元比=float((nz * w[:, None]).sum() / (w.sum() * nz.shape[1])),
                                                         扩展批比=float(nz.any(1).mean()), 平均扩展=float(((dlo + dhi) * w[:, None]).sum() / (w.sum() * nz.shape[1]))))
E = pd.DataFrame(exp)
print('-- K1b 区间中来自"按真实批更新的在线扩展"的部分：测试流单元（窗×通道）中扩展量非零的比例（层级宏平均，按种子）')
print(E.groupby(['种子', '集', '实体'])[['扩展单元比', '扩展批比', '平均扩展']].mean().groupby(['种子', '集']).mean().unstack('种子').round(4).to_string())

# ================= 6. 现场集 =================
print('\n#### 6. 现场集（补充；三种子注入不同，种子间部分独立；单位 = 集，骨干平均）')
frows = []
for met in FMETS:
    d = delta(WF, met, 'K1b'); RUNROWS.append(d.rename(f'现场:{met}|K1b−K0'))
    t = d.groupby(['集', '种子']).mean().unstack('种子'); t['留出两种子同号'] = np.sign(t[1]) == np.sign(t[2])
    print(f'-- {met} K1b−K0'); print(t.round(4).to_string()); print('   宏', {s: round(d[d.index.get_level_values("种子") == s].groupby("集").mean().mean(), 4) for s in ALL})
    if met in ('macro_AP', 'pt_VUS-PR'):
        x = sel(d, HO).groupby('集').mean()
        TESTS.append(dict(族='次', 检验=f'现场 {met} K1b−K0', 种子='12', 宏差=x.mean(), 集数=len(x), 集正=int((x > 1e-4).sum()), 集负=int((x < -1e-4).sum()),
                          集符号检验p=float(stats.binomtest(int((x > 0).sum()), len(x)).pvalue), 运行翻转p_条件=flip_exact(x.to_numpy()), 备注='5 个现场集各为一簇'))
d = delta(WF, '测试正常拒绝率', 'K1b') if '测试正常拒绝率' in WF else None
GF = G[~G['集'].isin(PUB)]
for col in ('起始检出', '检出'):
    d = (GF[f'{col}_K1b'] - GF[f'{col}_K0']).groupby([GF['集'], GF['种子']]).mean().unstack('种子')
    print(f'-- 现场 {col} K1b−K0（段平均，按集×种子）'); print(d.round(4).to_string())

# ================= 3. 多重比较校正 =================
T = pd.DataFrame(TESTS)
T['主p'] = T['簇翻转p_集加权'].fillna(T.get('运行翻转p_条件'))
for fam in ('主', '次'):
    k = (T['族'] == fam) & T['主p'].notna()
    T.loc[k, 'Holm'] = holm(T.loc[k, '主p']); T.loc[k, 'BH'] = bh(T.loc[k, '主p'])
print('\n#### 3. 显著性与多重比较（主族：留出种子 K1b−K0 的 AUPRC、VUS-PR；次族：按集/按骨干/K1b−K1a/段响应/现场）')
print('主p = 簇级符号翻转（数据集加权宏统计量）；单实体数据集与现场集无簇内重复，用运行间翻转（条件 p，不代表跨数据泛化）')
show(T[T['族'].isin(['主', '次'])].to_dict('records'), ['族', '检验', '种子', '宏差', '固定集CI低', '固定集CI高', '随机集t_CI低', '随机集t_CI高', '集正', '集负', '集符号检验p', '集t检验p', '簇正', '簇负', '主p', '簇Wilcoxon_p', 'Holm', 'BH', '块dz', '备注'])
print('\n参照：5 个数据集全同号时，集级符号检验的最小可达双侧 p = 0.0625；数据集加权的簇翻转 p 受 4 个单实体集主导，下限同量级。')

T.to_csv(f'{HERE}/检验汇总.csv', index=False)
R = pd.concat(RUNROWS, axis=1).reset_index(); R.to_csv(f'{HERE}/逐运行差值.csv', index=False)
E.to_csv(f'{HERE}/批边界扩展.csv', index=False)
