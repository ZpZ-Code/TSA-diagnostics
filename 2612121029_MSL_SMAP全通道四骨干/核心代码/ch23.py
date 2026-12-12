"""MSL / SMAP 全通道 × 四骨干最终计格：python ch23.py > summary_四骨干.txt
与 ch22.py（MLP 预览）、2612112244_MSL补充/msl21.py 同一套计算：K0/K1b 由 B5_19_evid 导出经 timemem19.run_job 离线重算；
基线严格口径同 strict_eval（TimesNet 全部方法读 results/strict_tn）。集级指标 = 各通道平均 → 三种子平均。
通道：四骨干公共集（训练段 ≥ 764 点，PatchTST/iTransformer 窗口 100 下 B5_14 校准至少要两批）：MSL 25、SMAP 48；
另把 MLP 在 7 个短通道（MSL T-8，SMAP A-5/A-6/A-8/A-9）上的结果单列为补充（T-9、D-12 任何骨干都跑不了）。
格子：每集 4 骨干 × 4 指标 × 3 α = 48 格，对四基线中最好者。"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); T = '/data/datasets/zpz/warehouse/TSA'
sys.path.insert(0, HERE)
import ch22                                          # noqa: E402  复用 msl21 / timemem19 的装载与 base_job
msl21, TM = ch22.msl21, ch22.TM
BASE = ch22.BASE; SEEDS = ch22.SEEDS; MP = ch22.MP
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']; OURS = ('B5_14(K0)', 'K1b')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500)


def has(ds, c, bb):
    return all(os.path.isfile(f'{TM.EV}/{ds}/{bb}/seed{s}/{c}/export.npz') for s in SEEDS)


def job(a):
    ds, ent, bb, seed = a
    msl21.DS, msl21.ENT = ds, ent
    B = msl21.base_job((bb, seed))
    rows, seg, _, _ = TM.run_job((ds, ent, bb, seed, None))
    R = [r for r in rows if r['分支'] in ('K0', 'K1b')]
    for r in R:
        r['分支'] = {'K0': 'B5_14(K0)', 'K1b': 'K1b'}[r['分支']]
    return B + R, seg


def cells(D, keys):
    """按 keys（不含 分支）三种子平均后，对四基线最好者计格；返回 (胜表, 差值表)。"""
    gm = D.groupby(['分支'] + keys + ['种子'])[MP].mean().groupby(['分支'] + keys).mean()
    best = pd.concat([gm.xs(b, level='分支') for b in BASE], keys=BASE).groupby(level=list(range(1, len(keys) + 1))).max()
    out = {}
    for br in OURS:
        v = gm.xs(br, level='分支').reindex(best.index)[MP]
        out[br] = (v > best[MP], v - best[MP])
    return out, gm, best


if __name__ == '__main__':
    com = {ds: [c for c in ch22.chans(ds) if all(has(ds, c, bb) for bb in BBS)] for ds in ('MSL', 'SMAP')}
    extra = {ds: [c for c in ch22.chans(ds) if c not in com[ds] and has(ds, c, 'MLP')] for ds in ('MSL', 'SMAP')}
    jobs = [(ds, c, bb, s) for ds in com for c in com[ds] for bb in BBS for s in SEEDS]
    jobs += [(ds, c, 'MLP', s) for ds in extra for c in extra[ds] for s in SEEDS]
    sys.path.insert(0, f'{T}/benchmark/code'); cwd = os.getcwd()
    import summarize; summarize.sliding_cache(sorted({(d, c) for d, c, _, _ in jobs})); os.chdir(cwd)
    with Pool(24) as p:
        O = p.map(job, jobs, chunksize=4)
    A = pd.DataFrame(sum([o[0] for o in O], [])); G = pd.DataFrame(sum([o[1] for o in O], []))
    A['公共'] = [c in com[d] for d, c in zip(A['集'], A['实体'])]
    A.to_csv(f'{HERE}/逐运行指标_四骨干.csv', index=False)
    D = A[A['公共']].copy()

    print('#### 0. 覆盖与核对')
    print('公共通道', {k: len(v) for k, v in com.items()}, ' 补充（仅 MLP）', extra, ' 运行数', len(jobs))
    print('K0 由导出重算 vs 导出（应为 0）', D[['K0_vs_export_val', 'K0_vs_export_test', 'K0_score_vs_export']].max().to_dict())
    print('发散（非有限分数）运行', D[D.get('diverged', 0) == 1].groupby(['集', '骨干', '分支']).size().to_dict())

    print('\n#### 1. 绝对指标（通道平均 → 三种子平均；α=1，F1 为三 α 平均）')
    for ds in com:
        d = D[D['集'] == ds]
        a1 = d[d.alpha == 1.0].groupby(['分支', '骨干', '种子'])[MP[:3]].mean().groupby(['分支', '骨干']).mean()
        f1 = d.groupby(['分支', '骨干', '种子'])['pt_F1@alpha'].mean().groupby(['分支', '骨干']).mean()
        tab = a1.join(f1)
        print(f'-- {ds}'); print(tab.round(4).unstack('骨干').to_string())
        print(f'-- {ds} 四骨干平均'); print(tab.groupby('分支').mean().round(4).to_string())

    print('\n#### 2. 格子：每集 4 骨干 × 4 指标 × 3 α = 48 格，对四基线中最好者（三种子平均）')
    out, gm, best = cells(D, ['集', '骨干', 'alpha'])
    for br in OURS:
        w = out[br][0]
        print(f'{br}: {int(w.values.sum())}/{w.size}  按集', w.sum(1).groupby(level=0).sum().to_dict(),
              ' 按骨干', w.sum(1).groupby(level=[0, 1]).sum().unstack(0).to_dict(), ' 按指标', w.sum().to_dict())
    for s in SEEDS:
        o, _, _ = cells(D[D['种子'] == s], ['集', '骨干', 'alpha'])
        print(f'种子 {s}:', {br: (int(o[br][0].values.sum()), o[br][0].sum(1).groupby(level=0).sum().to_dict()) for br in OURS})
    print('-- 每格最好基线是谁（计数）')
    print(pd.concat([gm.xs(b, level='分支') for b in BASE], keys=BASE).stack().unstack(0).idxmax(1).groupby(level=0).value_counts().to_string())
    print('-- 各格差值（我方 − 最好基线）')
    for br in OURS:
        print(br); print(out[br][1].round(4).to_string())
    print('-- K1b − K0 同格差值（正 = K1b 更好）')
    print((gm.xs('K1b', level='分支') - gm.xs('B5_14(K0)', level='分支'))[MP].round(4).to_string())

    print('\n#### 3. 与主表合并（主表严格口径 240 格 K1b 212/240、B5_14(K0) 198/240，见 Step 19 §6）')
    for br in OURS:
        print(f'{br}: MSL+SMAP {int(out[br][0].values.sum())}/96')

    print('\n#### 4. 逐通道：窗口 AUPRC（α=1，三种子平均，四骨干平均）')
    c = D[D.alpha == 1.0].groupby(['集', '实体', '骨干', '分支'])['win_AUPRC'].mean().groupby(['集', '实体', '分支']).mean().unstack('分支')
    c['最好基线'] = c[BASE].max(1); c['K1b−最好'] = c['K1b'] - c['最好基线']; c['K1b−K0'] = c['K1b'] - c['B5_14(K0)']
    for ds, g in c.groupby(level='集'):
        print(f'-- {ds}: K1b 胜最好基线 {int((g["K1b−最好"] > 0).sum())}/{len(g)} 通道；K1b>K0 {int((g["K1b−K0"] > 1e-4).sum())}，K1b<K0 {int((g["K1b−K0"] < -1e-4).sum())}')
        print(g[BASE + list(OURS) + ['K1b−最好', 'K1b−K0']].round(3).to_string())
    if len(G):
        G2 = G[[c in com[d] for d, c in zip(G['集'], G['实体'])]] if '集' in G and '实体' in G else G
        print('\n-- 段响应（公共通道全部段平均，K1b − K0）', {k: round(G2[f'{k}_K1b'].mean() - G2[f'{k}_K0'].mean(), 4) for k in ('检出', '起始检出')})

    print('\n#### 5. 补充：MLP 在短通道上（不进 96 格）')
    E = A[(~A['公共']) & (A.alpha == 1.0)]
    if len(E):
        print(E.groupby(['集', '实体', '分支'])['win_AUPRC'].mean().unstack('分支')[BASE + list(OURS)].round(3).to_string())
        M = A[A['骨干'] == 'MLP']
        o, _, _ = cells(M, ['集', 'alpha'])
        print('含短通道的 MLP 全通道（MSL 26、SMAP 52）格子', {br: (int(o[br][0].values.sum()), o[br][0].size) for br in OURS})
