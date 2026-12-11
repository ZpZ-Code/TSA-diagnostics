"""Step 18：适应授权与异常证据解耦——离线证据构造与评测。python evidence18.py [--procs 16]

输入：results/A1/B5_19_evid/<ds>/<骨干>/seed<k>/<实体>/export.npz（B5_14 轨道不变的在线分量导出；TimesNet 为逐样本选周期的严格推理）。
在线状态、更新授权全部沿用 B5_14；这里只改"证据怎么从分量构成分数"。

分量（逐窗口逐通道）
  R      冻结骨干在适配坐标下的残差
  dL     水平超带距离 = relu(|λ − m| − z·sd) = sqrt(dl²)
  a      G2 评分授权 ã（原实现：批内截至本窗口的有效片段对数振幅均值是否落在打分区间内）
  cm     G2 用的批内前缀平均对数振幅（由逐窗口局部振幅 amp 与批边界重算；核对 a ≡ [vlo ≤ cm ≤ vhi]）
  amp    当前窗口末端的局部对数振幅（以窗口末点结尾的 SEG 点片段，因果）
  dA3    relu(vlo − cm) + relu(cm − vhi)      振幅超带距离（前缀口径）
  dA4    relu(vlo − amp) + relu(amp − vhi)    振幅超带距离（局部口径）
  E      原水平证据 (1 − ã)·dl²
经验尾部证据（逐通道，源域正常校准 = 验证流同一套在线机制下的分量）：
  Z(x) = −log[(1 + #{校准值 ≥ x}) / (n + 1)]；超带型分量（dL、dA、E）在 x = 0 时 Z = 0（零超带 = 零证据）。
  Z ∈ [0, log(n + 1)]；测试值超过校准最大值时取到上限 log(n + 1)（尾部饱和）。
分支（逐通道相加，再按原方式取通道平均；现场集保留逐通道）：
  J0 = R + E（原分数）  J1 = Z_R  J2 = Z_R + Z_E  J3 = Z_R + min(Z_L, Z_A3)  J4 = Z_R + min(Z_L, Z_A4)
阈值：各分支取自身验证分数的 (100 − α) 分位（公开：窗口分数；现场：逐通道）。
评测（严格因果主口径）：点分数 = 以该点结尾的窗口分数，前 9 点不计；窗口 AUPRC / AUROC 与阈值无关。
测试标签只用于离线评测。
输出（本目录）：逐运行指标.csv、异常起始响应.csv
"""
import argparse, glob, json, os, sys, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'; RES = f'{T}/results'; EV = f'{RES}/A1/B5_19_evid'
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
WIN, ALPHAS, ONSET = 10, (0.5, 1.0, 5.0), 16
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
BR = ['J0', 'J1', 'J2', 'J3', 'J4']
TYPE_NAMES = {1: '尖峰', 2: '平移', 3: '漂移', 4: '噪声增大', 5: '卡死', 6: '增益', 7: '脱钩'}


# ---------------- 分量与证据 ----------------
def expand(per_batch, bsz):
    return np.repeat(per_batch, bsz, axis=0)


def prefix_mean(amp, bsz):
    """批内前缀平均（只对有完整历史的窗口；与 g2_authorisation 相同，float64 累加）"""
    out = np.full(amp.shape, np.nan); i = 0
    for n in bsz:
        blk = amp[i:i + n].astype(np.float64); ok = ~np.isnan(blk[:, 0])
        if ok.any():
            v = blk[ok]; out[i:i + n][ok] = np.cumsum(v, 0) / np.arange(1, len(v) + 1)[:, None]
        i += n
    return out


def parts(d, pre):
    R = d[f'{pre}_R'].astype(np.float64); dl2 = d[f'{pre}_dl2'].astype(np.float64); a = d[f'{pre}_a'].astype(np.float64)
    amp = d[f'{pre}_amp'].astype(np.float64); bsz = d[f'{pre}_bsz']
    vlo, vhi = expand(d[f'{pre}_vlo'], bsz).astype(np.float64), expand(d[f'{pre}_vhi'], bsz).astype(np.float64)
    cm = prefix_mean(amp, bsz)
    ok = ~np.isnan(cm)
    g2 = ((cm >= vlo) & (cm <= vhi)).astype(float)
    chk = float((g2[ok] != a[ok]).mean()) if ok.any() else np.nan                          # 前缀口径重算 ≡ 原 G2
    ex = lambda v: np.nan_to_num(np.maximum(vlo - v, 0) + np.maximum(v - vhi, 0), nan=0.0)
    return dict(R=R, dL=np.sqrt(np.maximum(dl2, 0)), E=(1 - a) * dl2, dA3=ex(cm), dA4=ex(amp), a=a), chk


def tail_z(cal, x, zero_rule):
    """逐通道经验尾部证据；cal、x: (n, C)、(N, C)"""
    n = cal.shape[0]; Z = np.empty_like(x)
    for c in range(x.shape[1]):
        s = np.sort(cal[:, c]); ge = n - np.searchsorted(s, x[:, c], side='left')
        Z[:, c] = -np.log((1 + ge) / (n + 1))
    if zero_rule:
        Z[x <= 0] = 0.0
    return Z, np.log(n + 1)


def branches(Pv, Pt):
    """→ {分支: (验证 (Nv,C), 测试 (N,C))}，以及诊断分量"""
    out, diag = {}, {}
    zs = {}
    for k, zr in (('R', False), ('dL', True), ('E', True), ('dA3', True), ('dA4', True)):
        zt, zmax = tail_z(Pv[k], Pt[k], zr); zv, _ = tail_z(Pv[k], Pv[k], zr)
        zs[k] = (zv, zt); diag[f'zmax'] = zmax
    m3 = (np.minimum(zs['dL'][0], zs['dA3'][0]), np.minimum(zs['dL'][1], zs['dA3'][1]))
    m4 = (np.minimum(zs['dL'][0], zs['dA4'][0]), np.minimum(zs['dL'][1], zs['dA4'][1]))
    out['J0'] = (Pv['R'] + Pv['E'], Pt['R'] + Pt['E'])
    out['J1'] = zs['R']
    out['J2'] = (zs['R'][0] + zs['E'][0], zs['R'][1] + zs['E'][1])
    out['J3'] = (zs['R'][0] + m3[0], zs['R'][1] + m3[1])
    out['J4'] = (zs['R'][0] + m4[0], zs['R'][1] + m4[1])
    lvl = {'J0': Pt['E'] > 0, 'J2': zs['E'][1] > 0, 'J3': m3[1] > 0, 'J4': m4[1] > 0}           # 水平类证据被释放的单元
    sat = {k: zs[k][1] >= diag['zmax'] - 1e-12 for k in zs}                                     # 尾部饱和的单元
    return out, lvl, sat, zs


# ---------------- 指标 ----------------
def win_metrics(y, s):
    from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, roc_curve
    p, r, _ = precision_recall_curve(y, s); fpr, tpr, _ = roc_curve(y, s)
    k = max(1, int(round(0.01 * len(s)))); top = np.argsort(-s, kind='stable')[:k]
    return dict(AUPRC=float(auc(r, p)), AUROC=float(roc_auc_score(y, s)),
                **{f'召回@FPR{q}': float(np.interp(q, fpr, tpr)) for q in (0.01, 0.05)}, 头部1误报占比=float((y[top] == 0).mean()))


def segs(lab):
    d = np.diff(np.concatenate([[0], (lab == 1).astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def onset_rows(base, s_by, thr_by, lvl_by, s0, s1, nW, extra):
    """异常段起始响应：窗口末点落在段内前 ONSET 个点的窗口（起始窗）"""
    w0, w1 = max(0, s0 - (WIN - 1)), min(nW, s1 - (WIN - 1))
    if w1 <= w0:
        return None
    wo = min(w1, w0 + ONSET)
    r = dict(base, 起点=int(s0), 长度=int(s1 - s0), **extra)
    for b in BR:
        s, t = s_by[b], thr_by[b]
        hit = np.where(s[w0:w1] > t)[0]
        r[f'检出_{b}'] = int(len(hit) > 0); r[f'起始检出_{b}'] = int((s[w0:wo] > t).any())
        r[f'延迟_{b}'] = int(hit[0]) if len(hit) else np.nan
        if b in lvl_by:
            r[f'起始水平证据释放比_{b}'] = float(lvl_by[b][w0:wo].mean())
    return r


def pub_job(a):
    from strict_eval import pt_metrics
    from metrics import prf
    ds, ent, bb, seed = a
    f = f'{EV}/{ds}/{bb}/seed{seed}/{ent}/export.npz'
    d = np.load(f); Pv, chv = parts(d, 'val'); Pt, cht = parts(d, 'test')
    nd = f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl_all = np.load(f'{nd}/point_labels.npy').astype(int); pl = pl_all[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    br, lvl, sat, zs = branches(Pv, Pt)
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed)
    rows, S, TH = [], {}, {}
    for b, (v, t) in br.items():
        sv, st = v.mean(1), t.mean(1); S[b] = st
        thr = {al: float(np.percentile(sv, 100 - al)) for al in ALPHAS}; TH[b] = thr[1.0]
        m = win_metrics(wl, st); pm = pt_metrics(st, pl, sw, {})
        nrm = wl == 0
        for al in ALPHAS:
            f_ = st > thr[al]
            rows.append(dict(base, 分支=b, alpha=al, win_AUPRC=m['AUPRC'], win_AUROC=m['AUROC'], **{'pt_AUC-ROC': pm['AUC_ROC'], 'pt_VUS-PR': pm['VUS_PR'],
                             'pt_F1@alpha': prf(st > thr[al], pl)[2]}, 召回_FPR1=m['召回@FPR0.01'], 召回_FPR5=m['召回@FPR0.05'], 头部1误报=m['头部1误报占比'],
                             自身阈值误报率=float(f_[nrm].mean()), 自身阈值检出率=float(f_[~nrm].mean()),
                             水平证据覆盖_正常=float(lvl[b][nrm].mean()) if b in lvl else np.nan,
                             水平证据覆盖_异常=float(lvl[b][~nrm].mean()) if b in lvl else np.nan))
    sd = dict(base, 分支='诊断', G2重算不一致比_验证=chv, G2重算不一致比_测试=cht, zmax=float(np.log(len(Pv['R']) + 1)))
    for k in zs:
        sd[f'饱和_{k}_正常'] = float(sat[k][wl == 0].mean()); sd[f'饱和_{k}_异常'] = float(sat[k][wl == 1].mean())
        sd[f'非零_{k}_正常'] = float((zs[k][1][wl == 0] > 0).mean()) if k != 'R' else np.nan
    rows.append(sd)
    lvl_w = {b: v.mean(1) for b, v in lvl.items()}                                              # 通道中释放水平证据的比例
    ons = []
    for s0, s1 in segs(pl_all):
        r = onset_rows(base, S, TH, lvl_w, s0, s1, len(wl), {})
        if r:
            ons.append(r)
    return rows, ons


def field_job(a):
    import summarize_perch as SP, summarize_perch_point as SPP
    from strict_eval import pt_metrics
    from metrics import prf, sliding_window
    ds, bb, seed = a
    PD = f'{T}/data/07_FieldV3/perch33_s{seed}'; SP.PD = SPP.PD = PD; SPP._D.clear()
    y, ign, _ = SP.cell_labels(ds); te, X = SPP.dset(ds)
    ev = [c for c in range(te.shape[1]) if (te[:, c] == 1).any() and (te[:, c] == 0).any()]
    d = np.load(f'{EV}/{ds}/{bb}/seed{seed}/{ds}/export.npz'); Pv, chv = parts(d, 'val'); Pt, cht = parts(d, 'test')
    br, lvl, sat, zs = branches(Pv, Pt)
    base = dict(集=ds, 实体=ds, 骨干=bb, 种子=seed)
    rows, TH = [], {}
    for b, (v, t) in br.items():
        thr = {al: np.percentile(v, 100 - al, axis=0) for al in ALPHAS}; TH[b] = thr[1.0]
        w, _ = SP.evaluate(t, y, ign, thr[1.0])
        per, hd, r1, r5 = [], [], [], []
        for c in ev:
            k = ~ign[:, c]; mw = win_metrics(y[k, c].astype(int), t[k, c]); hd.append(mw['头部1误报占比']); r1.append(mw['召回@FPR0.01']); r5.append(mw['召回@FPR0.05'])
            lab = te[WIN - 1:, c]; kk = lab != -1
            try:
                sw = max(1, sliding_window(X[:, c]))
            except Exception:
                sw = WIN
            try:
                per.append(pt_metrics(t[kk, c], (lab[kk] == 1).astype(int), sw, {})['VUS_PR'])
            except Exception:
                per.append(np.nan)
        for al in ALPHAS:
            f1, fa, de, cn, ca = [], [], [], [], []
            for c in ev:
                lab = te[WIN - 1:, c]; kk = lab != -1
                f1.append(prf(t[kk, c] > thr[al][c], lab[kk] == 1)[2])
                k = ~ign[:, c]; fl = t[:, c] > thr[al][c]
                fa.append(fl[k & ~y[:, c]].mean()); de.append(fl[y[:, c]].mean())
                if b in lvl:
                    cn.append(lvl[b][k & ~y[:, c], c].mean()); ca.append(lvl[b][y[:, c], c].mean())
            rows.append(dict(base, 分支=b, alpha=al, macro_AUPRC=w['macro_AUPRC'], macro_AUROC=w['macro_AUROC'], **{'pt_VUS-PR': float(np.nanmean(per)),
                             'pt_F1@alpha': float(np.mean(f1))}, 召回_FPR1=float(np.mean(r1)), 召回_FPR5=float(np.mean(r5)), 头部1误报=float(np.mean(hd)),
                             自身阈值误报率=float(np.mean(fa)), 自身阈值检出率=float(np.mean(de)),
                             水平证据覆盖_正常=float(np.mean(cn)) if cn else np.nan, 水平证据覆盖_异常=float(np.mean(ca)) if ca else np.nan))
    sd = dict(base, 分支='诊断', G2重算不一致比_验证=chv, G2重算不一致比_测试=cht, zmax=float(np.log(len(Pv['R']) + 1)))
    nm = np.stack([~ign[:, c] & ~y[:, c] for c in ev], 1); an = np.stack([y[:, c] for c in ev], 1)
    for k in zs:
        zt = zs[k][1][:, ev]; st_ = sat[k][:, ev]
        sd[f'饱和_{k}_正常'] = float(st_[nm].mean()); sd[f'饱和_{k}_异常'] = float(st_[an].mean())
        sd[f'非零_{k}_正常'] = float((zt[nm] > 0).mean()) if k != 'R' else np.nan
    rows.append(sd)
    z = np.load(f'{PD}/{ds}.npz'); h = len(z['labels']) // 2; nW = len(y); ons = []
    for e in z['events']:
        c, s0, s1, ty, amp = int(e[0]), int(e[1]) - h, int(e[2]) - h, int(e[3]), int(e[4])
        if c not in ev or s1 <= 0:
            continue
        r = onset_rows(dict(base, 通道=c), {b: br[b][1][:, c] for b in BR}, {b: TH[b][c] for b in BR},
                       {b: lvl[b][:, c].astype(float) for b in lvl}, s0, s1, nW, dict(类型=TYPE_NAMES.get(ty, str(ty)), 幅度档=amp))
        if r:
            ons.append(r)
    return rows, ons


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=16); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    tasks = json.load(open(os.environ.get('TASKS16', '/tmp/claude-1003/-data-datasets-zpz-warehouse-TSA/ce547208-d58b-44e1-b2cd-94fa9ec0e61d/scratchpad/tasks16.json')))
    pj = [(ds, ent, bb, s) for ds, ent, bb, s, pc in tasks if pc is None]
    fj = [(ds, bb, s) for ds, ent, bb, s, pc in tasks if pc is not None]
    if a.limit:
        pj, fj = pj[:a.limit], fj[:a.limit]
    R, O = [], []
    with Pool(a.procs) as p:
        for r, o in p.imap_unordered(field_job, fj, chunksize=1):
            R += r; O += o
        for r, o in p.imap_unordered(pub_job, pj, chunksize=1):
            R += r; O += o
    pd.DataFrame(R).to_csv(f'{HERE}/逐运行指标.csv', index=False)
    pd.DataFrame(O).to_csv(f'{HERE}/异常起始响应.csv', index=False)
    print('runs', len(pj) + len(fj), 'rows', len(R), 'segments', len(O))


if __name__ == '__main__':
    main()
