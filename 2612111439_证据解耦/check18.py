"""Step 18 稳健性与机制核对（不改变任何分支定义）：python check18.py [--procs 20] → 稳健性核对.csv
  1. 原始残差 R（不标定、不含 E，= Step 17 的 R14，此处为严格轨道）作为参照，分离"去掉 E"与"标定 R"两个效应；
  2. 窗口 AUPRC 的两种算法：主表用的梯形面积 auc(recall, precision) 与阶梯式平均精确率 AP。
     经验尾部证据在校准最大值处饱和、产生并列，梯形插值对并列偏乐观；用 AP 检查结论是否依赖这一点；
  3. 稀释：异常窗口中水平类证据对窗口分数的贡献占比（J0：E/(R+E)；J3/J4：min(Z_L,Z_A)/(Z_R+min)），
     以及含水平类证据的通道数占比。"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import evidence18 as V                                                    # noqa: E402

T = V.T; RES = V.RES


def metr(y, s):
    from sklearn.metrics import precision_recall_curve, auc, average_precision_score
    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p)), float(average_precision_score(y, s)), float(np.isclose(s, s.max()).mean())


def scores(d):
    Pv, _ = V.parts(d, 'val'); Pt, _ = V.parts(d, 'test')
    br, lvl, sat, zs = V.branches(Pv, Pt)
    out = {b: br[b][1] for b in ('J0', 'J1', 'J3', 'J4')}; out['R'] = Pt['R']
    lev = {'J0': Pt['E'], 'J3': np.minimum(zs['dL'][1], zs['dA3'][1]), 'J4': np.minimum(zs['dL'][1], zs['dA4'][1])}
    return out, lev


def pub_job(a):
    ds, ent, bb, seed = a
    d = np.load(f'{V.EV}/{ds}/{bb}/seed{seed}/{ent}/export.npz')
    wl = np.load(f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}/test_labels.npy').astype(int)
    S, lev = scores(d); rows = []
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed)
    for k, s in S.items():
        tr, ap, tie = metr(wl, s.mean(1)); r = dict(base, 分支=k, AUPRC梯形=tr, AP=ap, 最大值并列比=tie)
        if k in lev:
            an = wl == 1; tot = s[an].mean(1); lv = lev[k][an].mean(1)
            r['异常窗水平贡献占比'] = float(np.mean(np.where(tot > 0, lv / np.maximum(tot, 1e-300), 0)))
            r['异常窗含水平证据通道比'] = float((lev[k][an] > 0).mean())
        rows.append(r)
    return rows


def field_job(a):
    import summarize_perch as SP
    ds, bb, seed = a
    SP.PD = f'{T}/data/07_FieldV3/perch33_s{seed}'
    y, ign, _ = SP.cell_labels(ds)
    ev = [c for c in range(y.shape[1]) if y[:, c].any() and (~y[:, c] & ~ign[:, c]).any()]
    d = np.load(f'{V.EV}/{ds}/{bb}/seed{seed}/{ds}/export.npz')
    S, _ = scores(d); rows = []
    for k, s in S.items():
        m = np.array([metr(y[~ign[:, c], c].astype(int), s[~ign[:, c], c]) for c in ev])
        rows.append(dict(集=ds, 实体=ds, 骨干=bb, 种子=seed, 分支=k, AUPRC梯形=m[:, 0].mean(), AP=m[:, 1].mean(), 最大值并列比=m[:, 2].mean()))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=20); a = ap.parse_args()
    tasks = json.load(open('/tmp/claude-1003/-data-datasets-zpz-warehouse-TSA/ce547208-d58b-44e1-b2cd-94fa9ec0e61d/scratchpad/tasks16.json'))
    pj = [(ds, ent, bb, s) for ds, ent, bb, s, pc in tasks if pc is None]; fj = [(ds, bb, s) for ds, ent, bb, s, pc in tasks if pc is not None]
    R = []
    with Pool(a.procs) as p:
        for r in p.imap_unordered(field_job, fj, chunksize=1):
            R += r
        for r in p.imap_unordered(pub_job, pj, chunksize=1):
            R += r
    pd.DataFrame(R).to_csv(f'{HERE}/稳健性核对.csv', index=False); print('rows', len(R))


if __name__ == '__main__':
    main()
