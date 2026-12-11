"""Step 16 汇总：python analyze16.py > summary.txt；写出 逐运行指标_两轨道.csv、格子_两轨道.csv、机制对照单位.csv

输入（全部由既定脚本或本目录脚本生成）：
  原口径  公开集：benchmark/logs/a1main/<名>_<骨干>_a<α>_3s.csv（ax_main3.py 写出；B5_8 = b58s，B5_14 = b14s，对照 = abl<变体>）
                  基线 results/summary/all_runs_long_<骨干>.csv
          现场集：benchmark/logs/field_a1_<名>_{w,p}.csv（field_a1.py；B5_8 = b58f，B5_14 = b14f，对照 = ablf<变体>）
                  基线 results/summary/field_v33_runs.csv、field_v33_point_runs.csv
  严格轨道 本目录 严格轨道逐运行.csv（strict_eval.py）
格子：（数据集, 骨干, α, 指标），方法值 = 三种子均值（公开集先对 SMD 28 台取均值）；赢 = 高于四个基线中最好者。"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'; LG = f'{T}/benchmark/logs'
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
FIELD = [f'{n}_v33' for n in ['ClevelandCorral', 'Gugla', 'LSM-PS-MH', 'LSM-TN15', 'LSM-TT60']]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']; ALPHAS = (0.5, 1.0, 5.0)
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']                   # 公开集主表四项
MF = ['macro_AUROC', 'macro_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']                 # 现场集四项
OURS = {'B5_8': ('b58s', 'b58f'), 'B5_14': ('b14s', 'b14f')}
CTRL = ['F1A3', 'F2A2', 'F2A3', 'W1', 'P1', 'P2']
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 600)


# ---------------- 读入：原口径 ----------------
def load_pub_orig():
    rows = []
    for bb in BBS:
        b = pd.read_csv(f'{T}/results/summary/all_runs_long_{bb}.csv'); b = b[b.method.isin(BASE) & b.ds.isin(PUB)]
        rows.append(b.assign(方法=b.method))
        for name, (pn, _) in {**OURS, **{c: (f'abl{c}', None) for c in CTRL}}.items():
            for al in ALPHAS:
                f = f'{LG}/a1main/{pn}_{bb}_a{al}_3s.csv'
                if os.path.isfile(f):
                    d = pd.read_csv(f); d = d[d.ds.isin(PUB)]; rows.append(d.assign(方法=name))
    d = pd.concat(rows, ignore_index=True)
    d['alpha'] = d.alpha.astype(float)
    return d.rename(columns={'ds': '集', 'bb': '骨干', 'seed': '种子', 'entity': '实体'})[['方法', '集', '实体', '骨干', '种子', 'alpha', 'diverged'] + MP]


def load_field_orig():
    bw = pd.read_csv(f'{T}/results/summary/field_v33_runs.csv'); bp = pd.read_csv(f'{T}/results/summary/field_v33_point_runs.csv')
    k = ['ds', 'bb', 'method', 'alpha', 'seed']
    bw, bp = bw[bw.method.isin(BASE)], bp[bp.method.isin(BASE)]
    B = bw[k + ['macro_AUROC', 'macro_AUPRC']].merge(bp[k + ['pt_VUS-PR', 'pt_F1@alpha']], on=k)
    rows = [B]
    for name, (_, fn) in {**OURS, **{c: (None, f'ablf{c}') for c in CTRL}}.items():
        fw, fp = f'{LG}/field_a1_{fn}_w.csv', f'{LG}/field_a1_{fn}_p.csv'
        if os.path.isfile(fw) and os.path.isfile(fp):
            w, p = pd.read_csv(fw), pd.read_csv(fp)
            rows.append(w[k + ['macro_AUROC', 'macro_AUPRC']].merge(p[k + ['pt_VUS-PR', 'pt_F1@alpha']], on=k).assign(method=name))
    d = pd.concat(rows, ignore_index=True); d['alpha'] = d.alpha.astype(float); d['实体'] = d.ds
    return d.rename(columns={'ds': '集', 'bb': '骨干', 'seed': '种子', 'method': '方法'})[['方法', '集', '实体', '骨干', '种子', 'alpha'] + MF]


def load_strict():
    """严格轨道：strict_eval.py 分骨干两批写出（非 TimesNet 与 TimesNet），合并；与原口径一致，不剔除发散运行（计数时 NaN 自动跳过）"""
    fs = sorted(glob.glob(f'{HERE}/严格轨道逐运行*.csv'))
    if not fs:                      # 归档后两份中间文件已并入 逐运行指标_两轨道.csv（轨道 = 严格）
        f = f'{HERE}/逐运行指标_两轨道.csv'
        if not os.path.isfile(f):
            return None
        d = pd.read_csv(f, low_memory=False); d = d[d['轨道'] == '严格'].drop(columns=['轨道']).dropna(axis=1, how='all')
    else:
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d.drop_duplicates(['集', '实体', '骨干', '种子', '方法', 'alpha'])
    d['alpha'] = d.alpha.astype(float)
    return d


# ---------------- 格子计数 ----------------
def cells(d, mets, methods, seeds=(0, 1, 2), per_seed=False):
    """→ DataFrame（方法, 集, 骨干, alpha, 指标, 值, 最好基线, 赢）"""
    g = d[d['种子'].isin(seeds)].groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean()       # 先对实体（SMD 28 台）平均
    g = g.groupby(['方法', '集', '骨干', 'alpha']).mean() if not per_seed else g
    out = []
    for m in methods:
        if m not in g.index.get_level_values(0):
            continue
        A = g.xs(m, level='方法')
        Bm = pd.concat([g.xs(b, level='方法')[mets] for b in BASE], keys=BASE)
        best = Bm.groupby(level=list(range(1, Bm.index.nlevels))).max()
        best_name = Bm.groupby(level=list(range(1, Bm.index.nlevels))).idxmax()
        for idx in A.index:
            if idx not in best.index:
                continue
            for met in mets:
                out.append(dict(方法=m, **dict(zip(A.index.names, idx if isinstance(idx, tuple) else (idx,))), 指标=met, 值=A.loc[idx, met],
                                最好基线值=best.loc[idx, met], 最好基线=best_name.loc[idx, met][0], 赢=int(A.loc[idx, met] > best.loc[idx, met])))
    return pd.DataFrame(out)


def count_table(C, methods):
    r = []
    for m in methods:
        c = C[C['方法'] == m]
        if len(c):
            r.append(dict(方法=m, 格数=len(c), 赢=int(c['赢'].sum()), **{f'赢_{k}': int(v) for k, v in c.groupby('指标')['赢'].sum().items()}))
    return pd.DataFrame(r)


def macro(d, mets, methods, label):
    """数据集级宏平均：先对实体与种子平均，再对骨干平均（α=1；F1@α 取三个 α 的平均）"""
    a = d[d['方法'].isin(methods)]
    f1 = a.groupby(['方法', '集', '骨干'])[mets[-1]].mean()
    m = a[a.alpha == 1.0].groupby(['方法', '集', '骨干', '种子'])[mets[:-1]].mean().groupby(['方法', '集', '骨干']).mean()
    m[mets[-1] + '(三α)'] = f1
    return m.groupby(['方法', '集']).mean()


def unit_contrast(d, mets, a, b, c=None, e=None):
    """以（集, 实体, 种子）为单位、对骨干与 α（F1 三个 α，其余 α=1）平均后的配对差：a − b，或交互 (a − b) − (c − e)"""
    x = d[(d.alpha == 1.0) | (True)]
    rows = {}
    for met in mets:
        sub = x if met.endswith('F1@alpha') else x[x.alpha == 1.0]
        u = sub.groupby(['方法', '集', '实体', '种子'])[met].mean().unstack('方法')
        if not set([a, b] + ([c, e] if c else [])).issubset(u.columns):
            continue
        v = (u[a] - u[b]) if c is None else (u[a] - u[b]) - (u[c] - u[e])
        rows[met] = v.dropna()
    return pd.DataFrame(rows)


def summarize_units(U, label):
    out = []
    rng = np.random.default_rng(0)
    for met in U.columns:
        for ds, g in list(U[met].groupby(level='集')) + [('全部单位', U[met])]:
            x = g.to_numpy(); bs = rng.choice(x, (5000, len(x))).mean(1) if len(x) > 1 else np.array([x.mean()])
            nz = x[np.abs(x) > 1e-12]
            out.append(dict(对比=label, 指标=met, 集=ds, 单位数=len(x), 均值=x.mean(), 中位=np.median(x), 正=int((x > 1e-4).sum()), 负=int((x < -1e-4).sum()),
                            CI低=np.quantile(bs, 0.025), CI高=np.quantile(bs, 0.975), p=wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan))
        # 数据集级：每个集一个值（集内单位平均），检验方向在集之间是否一致
        dsm = U[met].groupby(level='集').mean()
        out.append(dict(对比=label, 指标=met, 集='数据集级（每集一值）', 单位数=len(dsm), 均值=dsm.mean(), 中位=dsm.median(), 正=int((dsm > 1e-4).sum()),
                        负=int((dsm < -1e-4).sum()), CI低=np.nan, CI高=np.nan, p=np.nan))
    return pd.DataFrame(out)


def seconds():
    rows = []
    for name, pat in (('B5_14', f'{T}/results/A1/B5_14_arch/*/*/seed*/*/alpha1.0/B5_14/result.json'),
                      ('B5_8', f'{T}/results/A1/B5_8_leanfix/*/*/seed*/*/alpha1.0/B5_8/result.json')):
        for f in glob.glob(pat):
            p = f.split('/')
            if p[-7] in PUB or p[-7] in FIELD:
                rows.append(dict(方法=name, 集=p[-7], 骨干=p[-6], 种子=int(p[-5][4:]), 秒=json.load(open(f))['seconds']))
    for m in ('M2N2', 'CANDI', 'TAFAS'):
        for bb in BBS:
            for f in glob.glob(f'{T}/results/{m}/*/{bb}/seed*/*/alpha1.0/*/result.json'):
                p = f.split('/')
                if (p[-7] in PUB or p[-7] in FIELD) and 'seconds' in (j := json.load(open(f))):
                    rows.append(dict(方法=m, 集=p[-7], 骨干=bb, 种子=int(p[-5][4:]), 秒=j['seconds'], 标签=p[-2]))
    return pd.DataFrame(rows)


def main():
    P, F, S = load_pub_orig(), load_field_orig(), load_strict()
    allm = BASE + ['B5_8', 'B5_14'] + CTRL
    # ---- 1. 原口径：格子 ----
    CP = cells(P, MP, ['B5_8', 'B5_14'] + CTRL); CF = cells(F, MF, ['B5_8', 'B5_14'] + CTRL)
    print('== 原口径 公开主表（三种子均值 vs 最好基线，240 格）'); print(count_table(CP, ['B5_8', 'B5_14'] + CTRL).to_string(index=False))
    print('\n== 原口径 现场集 v3.3（三种子均值，240 格）'); print(count_table(CF, ['B5_8', 'B5_14'] + CTRL).to_string(index=False))
    for nm, d, mets in (('公开', P, MP), ('现场', F, MF)):
        print(f'\n== 原口径 {nm} 逐种子计数（该种子方法值 vs 同种子基线最好者）')
        r = []
        for s in (0, 1, 2):
            c = cells(d, mets, ['B5_8', 'B5_14'], seeds=(s,))
            r += [dict(种子=s, 方法=m, 赢=int(c[c['方法'] == m]['赢'].sum())) for m in ('B5_8', 'B5_14')]
        print(pd.DataFrame(r).pivot(index='方法', columns='种子', values='赢').to_string())
    for nm, C in (('公开', CP), ('现场', CF)):
        print(f'\n== 原口径 {nm} 逐块胜格（B5_8 → B5_14）')
        bl = C[C['方法'].isin(['B5_8', 'B5_14'])].groupby(['方法', '集', '骨干'])['赢'].sum().unstack('方法')
        print(bl.to_string())
        print(f'== {nm} B5_14 与 B5_8 输赢翻转的格子数：', int((C[C['方法'] == 'B5_14'].set_index(['集', '骨干', 'alpha', '指标'])['赢'] != C[C['方法'] == 'B5_8'].set_index(['集', '骨干', 'alpha', '指标'])['赢']).sum()))
    # ---- 2. 原口径：绝对指标、相对提升、宏平均 ----
    for nm, d, mets in (('公开', P, MP), ('现场', F, MF)):
        M = macro(d, mets, BASE + ['B5_8', 'B5_14'], nm)
        print(f'\n== 原口径 {nm} 数据集级宏平均（α=1；F1 为三个 α 平均）'); print(M.unstack('方法').round(4).to_string())
        mm = M.groupby('方法').mean(); print(f'-- {nm} 全部数据集宏平均'); print(mm.round(4).to_string())
        print(f'-- {nm} 相对提升（B5_14 相对 NoTTA / 相对最好基线 / 相对 B5_8，按宏平均）')
        bestb = mm.loc[BASE].max()
        print(pd.DataFrame({'相对NoTTA': mm.loc['B5_14'] / mm.loc['NoTTA'] - 1, '相对最好基线': mm.loc['B5_14'] / bestb - 1, '相对B5_8': mm.loc['B5_14'] / mm.loc['B5_8'] - 1}).round(4).to_string())
    # ---- 3. 任务级胜负 ----
    for nm, d, mets in (('公开', P, MP), ('现场', F, MF)):
        print(f'\n== 原口径 {nm} 任务级胜负（每个（集, 实体, 骨干, 种子）任务；α=1；F1 为三个 α 平均；|差|>1e-4）')
        x = d[d['方法'].isin(BASE + ['B5_8', 'B5_14'])]
        r = []
        for met in mets:
            sub = x if met.endswith('F1@alpha') else x[x.alpha == 1.0]
            u = sub.groupby(['方法', '集', '实体', '骨干', '种子'])[met].mean().unstack('方法')
            for b in BASE + ['B5_8']:
                v = (u['B5_14'] - u[b]).dropna()
                r.append(dict(指标=met, 对手=b, 任务数=len(v), 胜=int((v > 1e-4).sum()), 负=int((v < -1e-4).sum())))
        print(pd.DataFrame(r).pivot(index='对手', columns='指标', values=['胜', '负']).to_string())
    # ---- 4. 种子稳定性 ----
    for nm, d, mets in (('公开', P, MP), ('现场', F, MF)):
        print(f'\n== 原口径 {nm} 种子间标准差（数据集级宏平均在三个种子上的标准差，α=1）')
        x = d[(d.alpha == 1.0) & d['方法'].isin(BASE + ['B5_8', 'B5_14'])].groupby(['方法', '集', '种子'])[mets].mean()
        print(x.groupby(['方法', '集']).std().groupby('方法').mean().round(4).to_string())
    # ---- 5. 严格轨道 ----
    if S is not None:
        SP_, SF_ = S[S['集'].isin(PUB)], S[S['集'].isin(FIELD)]
        CSP = cells(SP_, MP, ['B5_14'] + CTRL); CSF = cells(SF_, MF, ['B5_14'] + CTRL) if len(SF_) else pd.DataFrame()
        print('\n== 严格轨道 公开主表（三种子均值 vs 最好基线）'); print(count_table(CSP, ['B5_14'] + CTRL).to_string(index=False))
        if len(CSF):
            print('\n== 严格轨道 现场集'); print(count_table(CSF, ['B5_14'] + CTRL).to_string(index=False))
        for nm, d, mets in (('公开', SP_, MP), ('现场', SF_, MF)):
            if not len(d):
                continue
            M = macro(d, mets, BASE + ['B5_14'], nm)
            print(f'\n== 严格轨道 {nm} 数据集级宏平均'); print(M.unstack('方法').round(4).to_string()); print(M.groupby('方法').mean().round(4).to_string())
            r = []
            for s in (0, 1, 2):
                c = cells(d, mets, ['B5_14'], seeds=(s,)); r.append(dict(种子=s, 赢=int(c['赢'].sum()), 格数=len(c)))
            print(f'-- 严格轨道 {nm} 逐种子计数'); print(pd.DataFrame(r).to_string(index=False))
            bl = (CSP if nm == '公开' else CSF); bl = bl[bl['方法'] == 'B5_14'].groupby(['集', '骨干'])['赢'].sum().unstack('骨干')
            print(f'-- 严格轨道 {nm} B5_14 逐块胜格'); print(bl.to_string())
        # 原口径与严格口径的对照（同一批非 TimesNet 运行，只差点级聚合）
        print('\n== 原口径 vs 严格轨道：各方法宏平均的变化（公开集，α=1，四骨干）')
        a = P[P['方法'].isin(BASE + ['B5_14']) & (P.alpha == 1.0)].groupby(['方法', '骨干'])[MP].mean()
        b = SP_[SP_['方法'].isin(BASE + ['B5_14']) & (SP_.alpha == 1.0)].groupby(['方法', '骨干'])[MP].mean()
        print((b - a).round(4).to_string())
    # ---- 6. 交叉授权交互（单位 = 集 × 实体 × 种子，骨干平均）----
    outs = []
    for nm, d, mets in (('公开', P, MP), ('现场', F, MF)) + ((('严格公开', S[S['集'].isin(PUB)], MP), ('严格现场', S[S['集'].isin(FIELD)], MF)) if S is not None else ()):
        d2 = d.copy(); d2.loc[d2['方法'] == 'B5_14', '方法'] = 'F1A2'
        if nm.startswith('严格'):
            d2 = d2[d2['骨干'] != 'TIMESNET']
        for lab, args in (('交互{F1,F2}×{A2,A3}', ('F1A2', 'F1A3', 'F2A2', 'F2A3')), ('F1A2−F2A3', ('F1A2', 'F2A3')),
                          ('F1A2−F1A3', ('F1A2', 'F1A3')), ('F1A2−F2A2', ('F1A2', 'F2A2')), ('F1A3−F2A3', ('F1A3', 'F2A3')), ('F2A2−F2A3', ('F2A2', 'F2A3')),
                          ('B5_14−W1', ('F1A2', 'W1')), ('B5_14−P1', ('F1A2', 'P1')), ('B5_14−P2', ('F1A2', 'P2'))):
            U = unit_contrast(d2, mets, *args)
            if len(U):
                outs.append(summarize_units(U, lab).assign(轨道=nm))
    O = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()
    if len(O):
        O.to_csv(f'{HERE}/机制对照单位.csv', index=False)
        print('\n== 机制对照（单位 = 集 × 实体 × 种子，骨干平均；F1 为三个 α 平均，其余 α=1）')
        print(O[O['集'].isin(['全部单位', '数据集级（每集一值）'])].round(4).to_string(index=False))
        print('\n-- 按数据集（交互与主要对照）')
        print(O[~O['集'].isin(['全部单位', '数据集级（每集一值）']) & O['对比'].isin(['交互{F1,F2}×{A2,A3}', 'B5_14−W1', 'B5_14−P1', 'B5_14−P2'])].round(4).to_string(index=False))
    # ---- 7. 开销 ----
    Sec = seconds()
    print('\n== 运行开销（result.json 秒，墙钟，含调度并发干扰；公开集）')
    s = Sec[Sec['集'].isin(PUB)]
    print(s.groupby(['方法', '骨干'])['秒'].median().unstack('骨干').round(1).to_string())
    print(s.groupby(['方法', '种子'])['秒'].sum().unstack('种子').round(0).to_string())
    # ---- 写出 ----
    pd.concat([P.assign(轨道='原口径'), F.assign(轨道='原口径')] + ([S.assign(轨道='严格')] if S is not None else []), ignore_index=True).to_csv(f'{HERE}/逐运行指标_两轨道.csv', index=False)
    G = [CP.assign(轨道='原口径', 集合='公开'), CF.assign(轨道='原口径', 集合='现场')]
    if S is not None:
        G += [CSP.assign(轨道='严格', 集合='公开')] + ([CSF.assign(轨道='严格', 集合='现场')] if len(CSF) else [])
    pd.concat(G, ignore_index=True).to_csv(f'{HERE}/格子_两轨道.csv', index=False)


if __name__ == '__main__':
    main()
