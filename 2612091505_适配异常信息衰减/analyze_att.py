"""适配异常信息衰减诊断：由在线运行导出的 R0 / R1 / R2 / E 组合各评分分支，计算指标、误差变化分布与持续异常段轨迹。

  python analyze_att.py
输出（本目录）：
  逐任务指标.csv      每个（任务, 分支, α）一行：窗口 AUROC / AUPRC，点级 AUROC / VUS-PR / F1@α（主表口径 point_scores），
                      窗口误报率 / 检出率（阈值 = 本分支验证分数的 (100−α) 分位），固定误报率 1% / 5% 下的窗口召回率（事后诊断）；
                      以及核对量：R0 与 NoTTA 测试分数的相关与最大相对差，R2+E 与在线分数的最大相对差。
  逐任务误差变化.csv  每个（任务, 窗口类别, 量）一行：R0−R1、R1−R2、R1/R0、R2/R1 的分位数与下降比例；
                      以及持续异常段（≥ 512 个连续异常窗口）按四分段的 R0、R1、R2 中位数。
分支：R0、R1、R2、R0+E、R1+E、R2+E、E（逐通道相加后对通道取平均）。E = G2 评分授权下的 (1 − ã)·dl²。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/atten_2612091505/raw'
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/诊断/2612091358_评分授权解耦'); sys.path.insert(0, f'{T}/benchmark/code')
ALPHAS = (0.5, 1.0, 5.0)
QS = (0.1, 0.25, 0.5, 0.75, 0.9)


def parts(rec, ph):
    import decouple as DC
    R0, R1, R2, E = [], [], [], []
    for b in rec[ph]:
        n = b['r'].shape[0]
        a_s = DC.g2_authorisation(b['amps'], b['n_excl'], b['vlo'], b['vhi'], b['prev'], n)
        R0.append(b['r0']); R1.append(b['r1']); R2.append(b['r']); E.append((1 - a_s) * b['dl2'])
    return [torch.cat(x).double().numpy() for x in (R0, R1, R2, E)]


def branches(R0, R1, R2, E):
    return {'R0': R0.mean(1), 'R1': R1.mean(1), 'R2': R2.mean(1), 'R0+E': (R0 + E).mean(1), 'R1+E': (R1 + E).mean(1),
            'R2+E': (R2 + E).mean(1), 'E': E.mean(1)}


def qrow(x, **k):
    x = x[np.isfinite(x)]
    return dict(**k, n=len(x), **{f'q{int(q * 100)}': float(np.quantile(x, q)) if len(x) else np.nan for q in QS})


def task(f):
    from metrics import window_metrics, point_scores, get_metrics, prf
    name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
    Z = torch.load(f, weights_only=False); rec = Z['rec']; wl = Z['labels'].astype(int)
    Rv, Rt = parts(rec, 'val'), parts(rec, 'test')
    V, S = branches(*Rv), branches(*Rt)
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    nt = np.load(f'{nd}/test_scores.npy').astype(np.float64)
    chk = dict(R0与NoTTA相关=float(np.corrcoef(S['R0'], nt)[0, 1]), R0与NoTTA最大相对差=float(np.max(np.abs(S['R0'] - nt) / (np.abs(nt) + 1e-6))),
               R2加E与在线分数最大相对差=float(np.max(np.abs(S['R2+E'] - Z['test']) / (np.abs(Z['test']) + 1e-6))))
    nrm, ano = wl == 0, wl == 1
    rows = []
    for k in S:
        s, v = S[k], V[k]
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        w = window_metrics(s, wl, float(np.percentile(v, 99)))
        rec_at = {f'召回@误报{int(p * 100)}%': float((s[ano] > np.quantile(s[nrm], 1 - p)).mean()) for p in (0.01, 0.05)}
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            rows.append(dict(数据集=ds, 实体=ent, 骨干=bb, 分支=k, alpha=al, 阈值=thr, 窗口AUROC=w['AUROC'], 窗口AUPRC=w['AUPRC'],
                             点AUROC=float(m['AUC-ROC']), 点VUS_PR=float(m['VUS-PR']), 点F1_alpha=prf(ps > thr, pl)[2],
                             误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean()), **rec_at, **chk))
    # 误差变化分布（逐窗口，通道平均后）
    r0, r1, r2 = S['R0'], S['R1'], S['R2']
    drows = []
    for cls, msk in (('正常', nrm), ('异常', ano)):
        if not msk.any():
            continue
        for qn, x in (('R0−R1', r0 - r1), ('R1−R2', r1 - r2), ('R1/R0', r1 / np.maximum(r0, 1e-12)), ('R2/R1', r2 / np.maximum(r1, 1e-12))):
            drows.append(qrow(x[msk], 数据集=ds, 实体=ent, 骨干=bb, 类别=cls, 量=qn))
        drows[-4].update(下降比例=float((r1[msk] < r0[msk]).mean())); drows[-3].update(下降比例=float((r2[msk] < r1[msk]).mean()))
    # 持续异常段（≥ 512 个连续异常窗口）四分段中位数
    d = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    for si, (a, b) in enumerate([(a, b) for a, b in zip(st, en) if b - a >= 512]):
        q = np.linspace(a, b, 5).astype(int)
        for j in range(4):
            sl = slice(q[j], q[j + 1])
            drows.append(dict(数据集=ds, 实体=ent, 骨干=bb, 类别=f'持续段{si}（{b - a} 窗）', 量=f'第{j + 1}四分段',
                              R0中位数=float(np.median(r0[sl])), R1中位数=float(np.median(r1[sl])), R2中位数=float(np.median(r2[sl])),
                              R1比R0中位数=float(np.median(r1[sl] / np.maximum(r0[sl], 1e-12))), R2比R1中位数=float(np.median(r2[sl] / np.maximum(r1[sl], 1e-12))),
                              E非零比例=float((S['E'][sl] > 0).mean())))
    return rows, drows, (ds, bb, S['E'])


def main():
    fs = sorted(glob.glob(f'{RAW}/*.pt'))
    with Pool(10) as p:
        res = p.map(task, fs)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(f'{HERE}/逐任务指标.csv', index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(f'{HERE}/逐任务误差变化.csv', index=False)
    # E-only 在同一数据集不同骨干之间是否相同（E 不读骨干输出）
    E = {}
    for ds, bb, e in (x[2] for x in res):
        E.setdefault(ds, {})[bb] = e
    for ds, d in E.items():
        ks = sorted(d); ref = d[ks[0]]
        print(ds, {k: f'最大差 {float(np.max(np.abs(d[k] - ref))):.3g}' for k in ks})
    print('tasks', len(fs))


if __name__ == '__main__':
    main()
