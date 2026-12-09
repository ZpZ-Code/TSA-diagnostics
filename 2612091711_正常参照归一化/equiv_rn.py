"""等价性检验（Step 6）：N1 / N2 相对 N0 的误差增量，是否就是"窗口水平相对参照的平方偏离"。

  python equiv_rn.py        （在 analyze_rn.py 之后运行；结果以 类别='等价性' 追加到 逐任务轨迹.csv）
若 g 把归一化输入的均值偏移 u = (μ_w − μ_ref)/σ_w 完全投影掉，则 x̂ ≈ μ_ref + σ_w · g(z − u)，误差增量 ≈ (μ_w − μ_ref)²。
逐任务、在测试窗口 × 通道上做无截距回归 Δ = n_k − n0 ~ b · d²，d = 窗口水平 − 参照：
  d 取两种窗口水平：100 点窗口均值 μ_w（骨干归一化用的）与误差所取的最后 10 点均值。报告斜率 b、决定系数 R²、Spearman 相关。
只用已导出的数据与原始测试窗口（CPU），不跑骨干。"""
import glob, os, sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/refnorm_2612091711/raw'
sys.path.insert(0, f'{T}/诊断/2612091358_评分授权解耦')


def fit(y, x):
    b = float((x * y).sum() / (x * x).sum())
    r2 = float(1 - ((y - b * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return b, r2


def main():
    import decouple as DC
    R = DC.R
    rows = []
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(f'{RAW}/*.pt')):
        name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
        Z = torch.load(f, weights_only=False)
        X = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])['test']
        mw = X.double().mean(1).numpy(); mt = X[:, -10:].double().mean(1).numpy()
        rec = Z['rec']['test']
        n0 = torch.cat([b['n0'] for b in rec]).double().numpy()
        n1 = torch.cat([b['n1'] for b in rec]).double().numpy()
        n2 = torch.cat([b['n2'] for b in rec]).double().numpy()
        mref = torch.cat([b['m'][None].expand(b['n0'].shape[0], -1) for b in rec]).double().numpy()
        mu = Z['mu_tr'].double().numpy()[None]
        assert len(mw) == len(n0)
        for g, nk, ref in (('N1', n1, mu), ('N2', n2, mref)):
            y = (nk - n0).ravel()
            for lv, w in (('100点窗口均值', mw), ('末10点均值', mt)):
                x = ((w - ref) ** 2).ravel()
                b, r2 = fit(y, x)
                idx = rng.choice(len(y), min(len(y), 200000), replace=False)
                rows.append(dict(数据集=ds, 骨干=bb, 类别='等价性', 范围=g, 量=f'Δ ~ ({lv} − 参照)²',
                                 斜率b=b, R2=r2, Spearman=float(spearmanr(y[idx], x[idx]).correlation),
                                 增量占N_k比例中位数=float(np.median(np.clip(nk - n0, 0, None) / np.maximum(nk, 1e-12)))))
        print(ds, bb, flush=True)
    p = f'{HERE}/逐任务轨迹.csv'
    old = pd.read_csv(p); old = old[old['类别'] != '等价性']
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False)
    print(pd.DataFrame(rows)[['数据集', '骨干', '范围', '量', '斜率b', 'R2', 'Spearman', '增量占N_k比例中位数']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
