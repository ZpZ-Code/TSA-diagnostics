"""冻结验收：公开主表三方比较（候选 B5_8_leanfix 正式运行 / B5_7_lean 离线组合 / B5_5 冻结历史结果）。

  python freeze_compare.py
口径同 ax_main3：每格取三种子均值（SMD 先对 28 台平均），与四个基线各自三种子均值的最好者比较。
另按种子单独计数（某一种子的方法值 vs 同一种子的基线最好值），看种子稳定性。
输出：本目录 主表逐格_三种子.csv（240 格 × 三种子均值与逐种子值），并打印汇总。"""
import os
import pandas as pd

T = '/data/datasets/zpz/warehouse/TSA'
HERE = os.path.dirname(os.path.abspath(__file__))
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
DS = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
ALPHAS = ['0.5', '1.0', '5.0']
MS = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
NM = {'pt_AUC-ROC': 'AUROC', 'win_AUPRC': 'AUPRC', 'pt_VUS-PR': 'VUS-PR', 'pt_F1@alpha': 'F1@α'}
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']


def per_seed(df):
    """-> (bb, ds, alpha, metric, seed) 的值；SMD 先对 28 台平均"""
    df = df[df.ds.isin(DS)].copy(); df['alpha'] = df.alpha.astype(float).astype(str)
    return df.groupby(['bb', 'ds', 'alpha', 'seed'])[MS].mean().stack().rename_axis(['bb', 'ds', 'alpha', 'seed', 'metric'])


def a1(name):
    return per_seed(pd.concat([pd.read_csv(f'{T}/benchmark/logs/a1main/{name}_{bb}_a{al}_3s.csv') for bb in BBS for al in ALPHAS]))


def main():
    base = []
    for bb in BBS:
        b = pd.read_csv(f'{T}/results/summary/all_runs_long_{bb}.csv')
        base.append(pd.concat({m: per_seed(b[b.method == m]) for m in BASE}, axis=1).max(1))
    best_seed = pd.concat(base)                                      # 每个种子的基线最好值
    best3 = pd.concat([pd.concat({m: per_seed(pd.read_csv(f'{T}/results/summary/all_runs_long_{bb}.csv').query('method == @m'))
                                  .groupby(level=['bb', 'ds', 'alpha', 'metric']).mean() for m in BASE}, axis=1).max(1) for bb in BBS])
    V = {'B5_5（冻结，历史结果）': a1('B55s'), 'B5_7_lean（离线组合，修正前）': per_seed(pd.read_csv(f'{T}/benchmark/logs/attr/3s_V5aE2.csv')),
         'B5_8_leanfix（候选，正式运行）': a1('b58s')}
    rows = {}
    for k, s in V.items():
        n = s.reset_index().groupby(['bb', 'ds', 'alpha', 'metric']).seed.nunique()
        assert (n == 3).all(), (k, n[n != 3])
        rows[k] = s.groupby(level=['bb', 'ds', 'alpha', 'metric']).mean()
    C = pd.DataFrame(rows); C['最佳基线'] = best3
    for k in V:
        C['胜_' + k.split('（')[0]] = (C[k] > C['最佳基线']).astype(int)
    for k, s in V.items():
        for sd in (0, 1, 2):
            C[f'{k.split("（")[0]}_s{sd}'] = s.xs(sd, level='seed')
    out = C.reset_index().rename(columns={'bb': '骨干', 'ds': '数据集', 'alpha': 'α', 'metric': '指标'})
    out.to_csv(f'{HERE}/主表逐格_三种子.csv', index=False)
    short = [k.split('（')[0] for k in V]
    three = C.index.get_level_values('metric') != 'pt_VUS-PR'
    print('== 三种子主表（四项 /240，三项 /180）')
    for k, sk in zip(V, short):
        w = C['胜_' + sk]
        print(f'  {k}：{w.sum()}/240，三项 {w[three].sum()}/180；' + '，'.join(f'{NM[m]} {w.xs(m, level="metric").sum()}' for m in MS))
    print('== 逐种子计数（该种子的方法值 vs 同种子基线最好值）')
    for k, sk in zip(V, short):
        print(f'  {sk}：' + '，'.join(f's{sd} {int((C[f"{sk}_s{sd}"] > best_seed.xs(sd, level="seed").reindex(C.index)).sum())}' for sd in (0, 1, 2)))
    cand, b55, b57 = short[2], short[0], short[1]
    full = {sk: k for k, sk in zip(V, short)}
    for ref in (b55, b57):
        flip = C['胜_' + cand] != C['胜_' + ref]
        near = flip & (((C[full[cand]] - C['最佳基线']).abs() < 0.005) | ((C[full[ref]] - C['最佳基线']).abs() < 0.005))
        print(f'== 候选 vs {ref}：翻转 {flip.sum()}（得 {((C["胜_" + cand] == 1) & flip).sum()}，失 {((C["胜_" + cand] == 0) & flip).sum()}；其中任一方与最佳基线差 < 0.005 的 {near.sum()}）')
    for ref in (b55, b57):
        d = C[full[cand]] - C[full[ref]]
        print(f'== 四项指标平均变化（候选 − {ref}）：' + '，'.join(f'{NM[m]} {d.xs(m, level="metric").mean():+.4f}' for m in MS))
        print(pd.concat([C.groupby(level='ds')[['胜_' + ref, '胜_' + cand]].sum(),
                         d.groupby(level=['ds', 'metric']).mean().unstack('metric')[MS].rename(columns=NM).round(4)], axis=1).to_string())
        print(pd.concat([C.groupby(level='bb')[['胜_' + ref, '胜_' + cand]].sum(),
                         d.groupby(level=['bb', 'metric']).mean().unstack('metric')[MS].rename(columns=NM).round(4)], axis=1).to_string())
    print('== 数据集 × 骨干胜格（B5_5 / B5_7 离线 / 候选）')
    G = C.groupby(level=['ds', 'bb'])[['胜_' + s for s in short]].sum()
    G.columns = short; print(G.to_string())
    d = (C[full[cand]] - C[full[b57]]).groupby(level=['ds', 'bb']).mean()
    print('== 候选 − B5_7 离线（数据集 × 骨干，四项平均）'); print(d.round(4).to_string())


if __name__ == '__main__':
    main()
