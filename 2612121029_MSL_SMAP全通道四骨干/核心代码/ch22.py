"""MSL / SMAP 全通道（逐通道当实体，M2N2/telemanom 口径），先只看 MLP：python ch22.py > summary.txt
与 2612112244_MSL补充/msl21.py 同一套计算（K0/K1b 由 B5_19_evid 导出经 timemem19.run_job 离线重算；基线严格口径同 strict_eval），
只是实体从单个 P-15 / T-3 换成全部通道；集级指标 = 各通道平均（与主表 SMD 多实体同口径），再三种子平均。
格子：2 集 × MLP × 4 指标 × 3 α = 24 格。"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); T = '/data/datasets/zpz/warehouse/TSA'
P21 = f'{T}/诊断/2612112244_MSL补充'
sys.path.insert(0, P21); import msl_ext            # noqa: F401,E402  给 B5_14 core.data 补逐通道读取（须在 timemem19 之前）
_argv = sys.argv; sys.argv = [_argv[0], 'MSL', 'P-15']   # msl21 在导入时读 argv；实体随后由 job() 逐个覆盖
import msl21                                        # noqa: E402  复用 base_job（通过模块变量 DS/ENT 传实体）
sys.argv = _argv
TM, SE = msl21.TM, msl21.SE
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']; SEEDS = (0, 1, 2); BB = 'MLP'; MP = msl21.MP
D0 = f'{T}/data/03_Public'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)


def chans(ds):
    return sorted(p[:-6] for p in os.listdir(f'{D0}/{ds}') if p.endswith('_train'))


def job(a):
    ds, ent, seed = a
    msl21.DS, msl21.ENT = ds, ent
    B = msl21.base_job((BB, seed))
    rows, seg, _, _ = TM.run_job((ds, ent, BB, seed, None))
    R = [r for r in rows if r['分支'] in ('K0', 'K1b')]
    for r in R:
        r['分支'] = {'K0': 'B5_14(K0)', 'K1b': 'K1b'}[r['分支']]
    return B + R, seg


if __name__ == '__main__':
    jobs = [(ds, c, s) for ds in (sys.argv[1].split(',') if len(sys.argv) > 1 else ('MSL', 'SMAP')) for c in chans(ds) for s in SEEDS
            if os.path.isfile(f'{TM.EV}/{ds}/{BB}/seed{s}/{c}/export.npz')]
    sys.path.insert(0, f'{T}/benchmark/code'); cwd = os.getcwd()
    import summarize; summarize.sliding_cache(sorted({(d, c) for d, c, _ in jobs})); os.chdir(cwd)
    with Pool(24) as p:
        O = p.map(job, jobs)
    D = pd.DataFrame(sum([o[0] for o in O], [])); G = pd.DataFrame(sum([o[1] for o in O], []))
    D.to_csv(f'{HERE}/逐运行指标.csv', index=False)
    n = D.groupby('集')['实体'].nunique().to_dict()
    print('#### 0. 覆盖与核对'); print('通道数', n, '运行数', len(jobs))
    print('K0 由导出重算 vs 导出（应为 0）', D[['K0_vs_export_val', 'K0_vs_export_test', 'K0_score_vs_export']].max().to_dict())
    print('发散（非有限分数）运行', int(D.get('diverged', pd.Series(0)).fillna(0).sum()))

    print('\n#### 1. 绝对指标（通道平均 → 三种子平均；α=1，F1 为三 α 平均）')
    a1 = D[D.alpha == 1.0].groupby(['分支', '集', '种子'])[MP[:3]].mean().groupby(['分支', '集']).mean()
    f1 = D.groupby(['分支', '集', '种子'])['pt_F1@alpha'].mean().groupby(['分支', '集']).mean()
    print(a1.join(f1).round(4).unstack('集').to_string())

    print('\n#### 2. 格子：每集 MLP × 4 指标 × 3 α = 12 格，对四基线中最好者')
    gm = D.groupby(['分支', '集', 'alpha', '种子'])[MP].mean().groupby(['分支', '集', 'alpha']).mean()
    best = pd.concat([gm.xs(b, level='分支') for b in BASE], keys=BASE).groupby(level=[1, 2]).max()
    for br in ('B5_14(K0)', 'K1b'):
        w = gm.xs(br, level='分支').reindex(best.index)[MP] > best[MP]
        print(f'{br}: {int(w.values.sum())}/{w.size}  按集', w.sum(1).groupby(level=0).sum().to_dict(), ' 按指标', w.sum().to_dict())
    for s in SEEDS:
        g = D[D['种子'] == s].groupby(['分支', '集', 'alpha'])[MP].mean()
        bs = pd.concat([g.xs(b, level='分支') for b in BASE], keys=BASE).groupby(level=[1, 2]).max()
        print(f'种子 {s}:', {br: int((g.xs(br, level="分支").reindex(bs.index)[MP] > bs[MP]).values.sum()) for br in ('B5_14(K0)', 'K1b')})
    print('-- 各格差值（我方 − 最好基线）')
    for br in ('B5_14(K0)', 'K1b'):
        print(br); print((gm.xs(br, level='分支').reindex(best.index)[MP] - best[MP]).round(4).to_string())

    print('\n#### 3. 逐通道：K1b 与最好基线的窗口 AUPRC（α=1，三种子平均）')
    c = D[D.alpha == 1.0].groupby(['集', '实体', '分支'])['win_AUPRC'].mean().unstack('分支')
    c['最好基线'] = c[BASE].max(1); c['K1b−最好'] = c['K1b'] - c['最好基线']; c['K1b−K0'] = c['K1b'] - c['B5_14(K0)']
    for ds, g in c.groupby(level='集'):
        print(f'-- {ds}: K1b 胜最好基线 {int((g["K1b−最好"] > 0).sum())}/{len(g)} 通道；K1b>K0 {int((g["K1b−K0"] > 1e-4).sum())}，K1b<K0 {int((g["K1b−K0"] < -1e-4).sum())}')
        print(g[['NoTTA', 'M2N2', 'CANDI', 'TAFAS', 'B5_14(K0)', 'K1b', 'K1b−最好', 'K1b−K0']].round(3).to_string())
    if len(G):
        print('\n-- 段响应（全部段平均，K1b − K0）', {k: round(G[f'{k}_K1b'].mean() - G[f'{k}_K0'].mean(), 4) for k in ('检出', '起始检出')})
