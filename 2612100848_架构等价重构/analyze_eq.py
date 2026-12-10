"""Step 12 汇总：python analyze_eq.py → 逐项等价核对.csv、逐任务指标.csv、G2前缀因果.csv，并打印摘要
  逐项等价核对.csv  每个（任务, 设备, 比较项）一行：全程最大绝对差、出现差异的批数、首个差异批号、比较次数（锁步，确定性模式）
  逐任务指标.csv    每个（任务, 来源, α）一行，主表口径点级指标；来源：
                      锁步原实现 / 锁步重构（GPU 确定性锁步，同进程）；
                      重构正式入口（run.py，常规 GPU 模式）；历史导出 D0（B5_12 的 B5_8+G2 运行）、历史导出 S1（B5_13 的同一算法另一次运行）
  G2前缀因果.csv    每个（任务, 设备, 批, 截断位置）一行"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
sys.path.insert(0, f'{T}/benchmark/code')
EQ = f'{T}/results/A1/B5_14_arch/equiv'
SRC = {'重构正式入口': f'{T}/results/A1/B5_14_arch/raw', '历史导出D0': f'{T}/results/A1/B5_12_rankwit/raw/D0', '历史导出S1': f'{T}/results/A1/B5_13_dualwit/raw/S1'}
ALPHAS = (0.5, 1.0, 5.0)
TASKS = [(d, e, b) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'))
         for b in ('MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER')]


def metrics(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb = args
    pl = np.load(f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    S = {}
    p = f'{EQ}/{ds}_{ent}_{bb}_cuda.pt'
    if os.path.isfile(p):
        z = torch.load(p, weights_only=False)
        S['锁步原实现'] = (z['test_ref'], z['val_ref']); S['锁步重构'] = (z['test_new'], z['val_new'])
    for k, d in SRC.items():
        q = f'{d}/{ds}_{ent}_{bb}.pt'
        if os.path.isfile(q):
            z = torch.load(q, weights_only=False); S[k] = (np.asarray(z['test']), np.asarray(z['val']))
    rows = []
    for k, (s, v) in S.items():
        s, v = s.astype(np.float64), v.astype(np.float64)
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            rows.append(dict(数据集=ds, 骨干=bb, 来源=k, alpha=al, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                             点F1_alpha=prf(ps > thr, pl)[2]))
    # 窗口分数差异
    diffs = {}
    for a, b in (('锁步重构', '锁步原实现'), ('重构正式入口', '历史导出D0'), ('历史导出S1', '历史导出D0'), ('重构正式入口', '锁步重构')):
        if a in S and b in S:
            x, y = S[a][0].astype(np.float64), S[b][0].astype(np.float64)
            diffs[f'{a}-{b}'] = dict(逐位相同=bool(np.array_equal(S[a][0], S[b][0]) and np.array_equal(S[a][1], S[b][1])),
                                     测试分数最大相对差=float(np.max(np.abs(x - y) / (np.abs(y) + 1e-6))))
    return rows, dict(数据集=ds, 骨干=bb, diffs=diffs)


def main():
    eq, cz = [], []
    for p in sorted(glob.glob(f'{EQ}/*.pt')):
        z = torch.load(p, weights_only=False)
        name = os.path.basename(p)[:-3]
        dev = name.rsplit('_', 1)[1]
        for k, v in z['cmp'].items():
            eq.append(dict(任务=z['task'].rsplit('_', 1)[0], 设备=dev, 比较项=k, 最大绝对差=v['max_abs'], 差异批数=v['n_diff'], 首个差异批=v['first'], 比较次数=v['n'],
                           批数=z['n_batches'], 非确定性算子=';'.join(z.get('nondet_ops', [])), 秒=round(z['seconds'])))
        for c in z['causality']:
            cz.append(dict(任务=z['task'].rsplit('_', 1)[0], 设备=dev, **c))
    E = pd.DataFrame(eq); Cz = pd.DataFrame(cz)
    E.to_csv(f'{HERE}/逐项等价核对.csv', index=False); Cz.to_csv(f'{HERE}/G2前缀因果.csv', index=False)
    with Pool(20) as pool:
        res = pool.map(metrics, TASKS)
    M = pd.DataFrame([r for x in res for r in x[0]]); M.to_csv(f'{HERE}/逐任务指标.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 300)
    print('== 锁步等价：每个（任务, 设备）是否全部比较项逐位相同（排除"因果/"布局对照项）')
    e2 = E[~E['比较项'].str.startswith('因果/')]
    g = e2.groupby(['设备', '任务']).agg(比较项数=('比较项', 'nunique'), 有差异项数=('最大绝对差', lambda s: int((s != 0).sum())), 最大差=('最大绝对差', 'max'), 批数=('批数', 'first'),
                                         非确定性算子=('非确定性算子', 'first'), 秒=('秒', 'first'))
    print(g.to_string())
    print('\n== 比较项清单（任一任务出现差异的项）'); print(e2[e2['最大绝对差'] != 0].to_string(index=False) if (e2['最大绝对差'] != 0).any() else '无')
    print('\n比较项：', ', '.join(sorted(e2['比较项'].unique())))
    print('\n== G2 前缀因果'); print(Cz.groupby(['设备', '任务']).agg(G2前缀授权翻转=('G2前缀评分授权翻转', 'sum'), G2前缀分数最大差=('G2前缀分数最大差', 'max'),
                                                                R前缀最大差=('R前缀最大差', 'max'), G0前缀授权翻转=('G0前缀评分授权翻转', 'sum'),
                                                                G0前缀分数最大差=('G0前缀分数最大差', 'max')).to_string())
    print('\n== 窗口分数差异'); print(pd.DataFrame([dict(数据集=x[1]['数据集'], 骨干=x[1]['骨干'], 比较=k, **v) for x in res for k, v in x[1]['diffs'].items()]).to_string(index=False))
    print('\n== 240 格逐格比较（四指标 × 三 α × 20 任务）')
    out = []
    for a, b in (('锁步重构', '锁步原实现'), ('重构正式入口', '历史导出D0'), ('历史导出S1', '历史导出D0')):
        X = M[M['来源'] == a].set_index(['数据集', '骨干', 'alpha']); Y = M[M['来源'] == b].set_index(['数据集', '骨干', 'alpha'])
        idx = X.index.intersection(Y.index)
        w = l = eq_ = 0; mx = 0.0
        for met in ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha'):
            d = (X.loc[idx, met] - Y.loc[idx, met]).to_numpy()
            w += int((d > 1e-4).sum()); l += int((d < -1e-4).sum()); eq_ += int((d == 0).sum()); mx = max(mx, float(np.abs(d).max()))
        out.append(dict(比较=f'{a} vs {b}', 格数=4 * len(idx), 胜=w, 负=l, 平=4 * len(idx) - w - l, 完全相等=eq_, 最大指标差=mx))
    print(pd.DataFrame(out).to_string(index=False))
    print('\n== 平均指标（α=1）'); print(M[M.alpha == 1.0].groupby('来源')[['点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
