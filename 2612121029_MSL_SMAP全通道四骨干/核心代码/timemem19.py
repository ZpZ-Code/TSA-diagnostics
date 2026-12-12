"""Step 19：计算批次与异常证据时间记忆解耦（离线；复用 Step 18 的 export.npz，B5_14 轨道不变，不训练、不改更新授权）。
python timemem19.py --stage screen|full [--procs 20]

评分固定为原式 S_c = R_c + (1 − a_c)·dl²_c，窗口分数 = 通道平均（现场集逐通道）。只改评分授权 a 的振幅统计量：
  K0   原 G2：批内前缀平均对数振幅 cm ∈ [vlo_t, vhi_t]（vlo_t/vhi_t = 打分时的动态区间，已含在线扩展）
  K1a  当前 64 点局部对数振幅 amp ∈ [vlo_t, vhi_t]（原区间，统计量口径不匹配，仅作机制诊断）
  K1b  amp ∈ [L_lo − Δlo_t, L_hi + Δhi_t]：L = 源域（训练 + 验证）逐点局部振幅的 [1−W_Q, W_Q] 分位；
       Δlo_t = v_lo − vlo_t ≥ 0、Δhi_t = vhi_t − v_hi ≥ 0 为原区间在线扩展量（对数振幅单位），按位置平移原样传递
  K2   roll ∈ [vlo_t, vhi_t]：roll = 最近 256 个有效局部振幅观测的均值，跨计算批次连续，不在批边界清空。
       原静态区间本来就是在源域"256 个连续片段的均值（步长 64）"上标定的，与 roll 同一统计量，所以直接沿用原区间（含扩展）
  K3   U = max(e_fast, e_slow)，e_fast = dist(amp, K1b 区间)/σ_fast，e_slow = dist(roll, 原区间)/σ_slow；
       σ = 1.4826·MAD（源域该统计量），下限 1e-3；判决 a = 1[U ≤ τ_c]，τ_c 取源域 U 的 (1 − r0_c) 分位，
       r0_c = 原 G2 在验证流（正常校准）上的拒绝率 mean(1 − ã)；r0_c = 0 时 τ_c = +∞
边界情况：
  历史不足   无完整 64 点片段的窗口（只在不连续测试流的第一批）沿用原 ã（原实现的 fallback）；
             roll：验证流以训练段末尾 255 个局部振幅预热（验证段紧接训练段）；测试流仅当 test_continues_train 时以验证流末尾 255 个预热，
             否则从空开始、不足 256 个时取已有观测的均值
  平坦通道   局部振幅被下限截断为 log S_MIN；roll 以 log S_MIN 为参照累加偏差（全平坦时恰等于 log S_MIN），区间比较用闭区间、float64
  分位并列   闭区间判决（与原实现相同）；τ 用 method='higher'，并报告实际达到的源域拒绝率
  测试流不连续  见"历史不足"
批次边界敏感性：固定适配状态（逐窗口区间取真实批的值）与振幅序列，把 K0 的虚拟评分批起点平移 o ∈ {64, 128, 192}，比较授权与分数。
输出（本目录）：逐任务指标_<stage>.csv、段响应_<stage>.csv、批位置_<stage>.csv、批起点敏感性_<stage>.csv
"""
import argparse, json, os, sys, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'; RES = f'{T}/results'; EV = f'{RES}/A1/B5_19_evid'
B14 = f'{T}/baselines/A1/B5_14_arch'
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
WIN, ALPHAS, ONSET, NROLL, LONG, TAILP = 10, (0.5, 1.0, 5.0), 16, 256, 128, 64
BR = ['K0', 'K1a', 'K1b', 'K2', 'K3']
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
SCREEN = [(d, e) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'))]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']


# ---------------- 源域振幅 ----------------
def source_amps(ds, ent, bb, perch=None):
    """→ (训练段逐点局部振幅, 验证段逐点局部振幅, v_lo, v_hi)：与 SourceAnchor.fit_static 相同的构造（CPU）"""
    sys.path.insert(0, B14)
    import torch
    from core import data as PD
    if perch:                                         # core.data 在导入时读 PERCH；同一进程跑不同种子的现场集，逐次改写
        PD.PERCH_DIR = perch; PD.PERCH = json.load(open(f'{perch}/meta.json'))
    from core.backbones import INPUT_WIN
    from core.ops import stream_points, segments, log_amplitude, quantile_rows
    from core.config import SEG, B, W_Q, AMP_CAL_STRIDE
    torch.set_num_threads(1)
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    tr, va = stream_points(D['train']).float(), stream_points(D['val']).float()
    vt = log_amplitude(segments(tr, torch.arange(SEG - 1, len(tr))))
    vv = log_amplitude(segments(va, torch.arange(SEG - 1, len(va))))
    bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), AMP_CAL_STRIDE)])
    Dv = torch.cat([bm(vt), bm(vv)])
    return vt.double().numpy(), vv.double().numpy(), quantile_rows(Dv, 1 - W_Q).double().numpy(), quantile_rows(Dv, W_Q).double().numpy(), \
        bool(PD.test_continues_train(ds, ent)), float(np.log(0.01))


def rolling(amp, seed, ref):
    """最近 NROLL 个有效观测（NaN 跳过）的均值；seed = 预热历史 (k, C)；以 ref 为参照累加偏差，平坦通道恰为 ref"""
    x = np.concatenate([seed, amp]) if seed is not None and len(seed) else amp.copy()
    ok = ~np.isnan(x[:, 0]); dev = np.where(ok[:, None], x - ref, 0.0)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(dev, 0)]); cn = np.concatenate([[0], np.cumsum(ok)])
    out = np.full(x.shape, np.nan)
    idx = np.where(ok)[0]
    # 对每个有效位置 i：取最近 NROLL 个有效观测 → 第 cn[i+1]−NROLL .. cn[i+1]−1 个有效值
    pos = np.searchsorted(cn, np.maximum(cn[idx + 1] - NROLL, 0), side='left')        # 区间起点在 x 中的下标（cn[pos] ≥ 起始计数）
    n = cn[idx + 1] - cn[pos]
    out[idx] = ref + (cs[idx + 1] - cs[pos]) / n[:, None]
    k = 0 if seed is None else len(seed)
    return out[k:]


def prefix_mean(amp, bounds):
    out = np.full(amp.shape, np.nan)
    for s0, s1 in bounds:
        blk = amp[s0:s1]; ok = ~np.isnan(blk[:, 0])
        if ok.any():
            v = blk[ok]; out[s0:s1][ok] = np.cumsum(v, 0) / np.arange(1, len(v) + 1)[:, None]
    return out


def bounds_of(bsz, n, offset=0):
    if offset == 0:
        e = np.cumsum(bsz); s = e - bsz; return list(zip(s, e))
    cuts = [0] + list(range(offset, n, 256)) + [n]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def inside(x, lo, hi):
    return ((x >= lo) & (x <= hi)).astype(float)


def dist(x, lo, hi):
    return np.maximum(lo - x, 0) + np.maximum(x - hi, 0)


class Auth:
    """一个运行的五种评分授权（验证流、测试流）"""

    def __init__(self, d, src):
        vt, vv, self.v_lo, self.v_hi, self.contig, self.ref = src
        loc = np.concatenate([vt, vv])
        sys.path.insert(0, B14)
        from core.config import W_Q
        self.L_lo, self.L_hi = np.quantile(loc, 1 - W_Q, axis=0), np.quantile(loc, W_Q, axis=0)
        slow_src = rolling(np.concatenate([vt, vv]), None, self.ref)[NROLL - 1:]                 # 只取满 256 个观测的位置
        mad = lambda u: 1.4826 * np.median(np.abs(u - np.median(u, 0)), 0)
        self.sf, self.ss = np.maximum(mad(loc), 1e-3), np.maximum(mad(slow_src), 1e-3)
        n = min(len(loc) - NROLL + 1, len(slow_src))
        U_src = np.maximum(dist(loc[NROLL - 1:][:n], self.L_lo, self.L_hi) / self.sf, dist(slow_src[:n], self.v_lo, self.v_hi) / self.ss)
        a_val = d['val_a'].astype(float); okv = ~np.isnan(d['val_amp'][:, 0])
        self.r0 = 1 - a_val[okv].mean(0)
        self.tau = np.array([np.quantile(U_src[:, c], 1 - r, method='higher') if r > 0 else np.inf for c, r in enumerate(self.r0)])
        self.src_rej = (U_src > self.tau).mean(0)
        self.vt_tail = vt[-(NROLL - 1):]
        self.d = d

    def stream(self, pre, seed, offset=0):
        d = self.d; amp = d[f'{pre}_amp'].astype(np.float64); bsz = d[f'{pre}_bsz']
        vlo = np.repeat(d[f'{pre}_vlo'], bsz, 0).astype(np.float64); vhi = np.repeat(d[f'{pre}_vhi'], bsz, 0).astype(np.float64)
        a0 = d[f'{pre}_a'].astype(float); nan = np.isnan(amp[:, 0])
        A = {}
        cm = prefix_mean(amp, bounds_of(bsz, len(amp), offset))
        A['K0'] = np.where(nan[:, None], a0, inside(cm, vlo, vhi))
        if offset:
            return A['K0']
        dlo, dhi = np.maximum(self.v_lo - vlo, 0), np.maximum(vhi - self.v_hi, 0)                 # 原区间的在线扩展量
        flo, fhi = self.L_lo - dlo, self.L_hi + dhi
        roll = rolling(amp, seed, self.ref)
        A['K1a'] = np.where(nan[:, None], a0, inside(amp, vlo, vhi))
        A['K1b'] = np.where(nan[:, None], a0, inside(amp, flo, fhi))
        A['K2'] = np.where(np.isnan(roll[:, 0])[:, None], a0, inside(roll, vlo, vhi))
        U = np.maximum(dist(amp, flo, fhi) / self.sf, dist(roll, vlo, vhi) / self.ss)
        A['K3'] = np.where(nan[:, None] | np.isnan(roll[:, 0])[:, None], a0, (U <= self.tau).astype(float))
        return A, cm


# ---------------- 指标 ----------------
def wm(y, s):
    from sklearn.metrics import precision_recall_curve, auc, roc_curve, average_precision_score
    p, r, _ = precision_recall_curve(y, s); fpr, tpr, _ = roc_curve(y, s)
    return dict(AUPRC=float(auc(r, p)), AP=float(average_precision_score(y, s)), R1=float(np.interp(0.01, fpr, tpr)), R5=float(np.interp(0.05, fpr, tpr)))


def segs(lab):
    d = np.diff(np.concatenate([[0], (lab == 1).astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def seg_rows(base, S, TH, REL, s0, s1, nW, extra):
    w0, w1 = max(0, s0 - (WIN - 1)), min(nW, s1 - (WIN - 1))
    if w1 <= w0:
        return None
    r = dict(base, 起点=int(s0), 长度=int(s1 - s0), **extra); wo = min(w1, w0 + ONSET)
    long_ = (s1 - s0) >= LONG; wt0 = max(w0, w1 - TAILP)
    for b in BR:
        s, t, rel = S[b], TH[b], REL[b]
        r[f'检出_{b}'] = int((s[w0:w1] > t).any()); r[f'起始检出_{b}'] = int((s[w0:wo] > t).any()); r[f'起始释放_{b}'] = float(rel[w0:wo].mean())
        if long_:
            r[f'末段检出率_{b}'] = float((s[wt0:w1] > t).mean()); r[f'末段释放_{b}'] = float(rel[wt0:w1].mean())
    return r


def pos_rows(base, A, dl2, y, bsz):
    """评分批内位置（32 个窗口一档）上的拒绝率与证据释放率；y 为逐单元（或逐窗口）标签"""
    pos = np.concatenate([np.arange(n) for n in bsz]) // 32
    rows = []
    for b in BR:
        rej = (1 - A[b]); rel = rej * (dl2 > 0)
        for p in np.unique(pos):
            k = pos == p
            for lab, m in (('正常', ~y), ('异常', y)):
                mm = m[k] if m.ndim == 1 else m[k]
                rr = rej[k][mm] if m.ndim == 2 else rej[k][mm]
                if rr.size:
                    rows.append(dict(base, 分支=b, 批内位置档=int(p), 标签=lab, 拒绝率=float(rr.mean()), 释放率=float((rel[k][mm]).mean())))
    return rows


def run_job(a):
    from strict_eval import pt_metrics
    from metrics import prf
    ds, ent, bb, seed, perch = a
    field = perch is not None
    d = np.load(f'{EV}/{ds}/{bb}/seed{seed}/{ent}/export.npz')
    src = source_amps(ds, ent, bb, perch.split('=', 1)[1] if field else None)
    au = Auth(d, src)
    chk = dict(vlo_recompute_err=float(np.abs(au.v_lo - d['val_vlo'][0]).max()), vhi_recompute_err=float(np.abs(au.v_hi - d['val_vhi'][0]).max()))
    Av, cmv = au.stream('val', au.vt_tail)
    At, cmt = au.stream('test', np.asarray(d['val_amp'], np.float64)[-(NROLL - 1):] if au.contig else None)
    chk['K0_vs_export_val'] = float((Av['K0'] != d['val_a']).mean()); chk['K0_vs_export_test'] = float((At['K0'] != d['test_a']).mean())
    Rv, Dv = d['val_R'].astype(np.float64), d['val_dl2'].astype(np.float64); Rt, Dt = d['test_R'].astype(np.float64), d['test_dl2'].astype(np.float64)
    Sv = {b: Rv + (1 - Av[b]) * Dv for b in BR}; St = {b: Rt + (1 - At[b]) * Dt for b in BR}
    chk['K0_score_vs_export'] = float(np.abs(St['K0'].mean(1) - d['test_S']).max() / max(1e-12, np.abs(d['test_S']).max()))
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed)
    rows, seg, pos, sens = [], [], [], []
    base_r = dict(base, **chk, **{f'源域拒绝率_K3': float(au.src_rej.mean()), '原G2验证拒绝率': float(au.r0.mean())})
    for b in BR:
        base_r[f'验证拒绝率_{b}'] = float((1 - Av[b]).mean()); base_r[f'验证释放率_{b}'] = float(((1 - Av[b]) * (Dv > 0)).mean())
    if not field:
        nd = f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}'
        wl = np.load(f'{nd}/test_labels.npy').astype(bool); pl_all = np.load(f'{nd}/point_labels.npy').astype(int); pl = pl_all[WIN - 1:]
        sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
        TH, SW, REL = {}, {}, {}
        for b in BR:
            sv, st = Sv[b].mean(1), St[b].mean(1); SW[b] = st
            thr = {al: float(np.percentile(sv, 100 - al)) for al in ALPHAS}; TH[b] = thr[1.0]
            REL[b] = ((1 - At[b]) * (Dt > 0)).mean(1)
            m = wm(wl.astype(int), st); pm = pt_metrics(st, pl, sw, {})
            for al in ALPHAS:
                rows.append(dict(base_r, 分支=b, alpha=al, win_AUPRC=m['AUPRC'], win_AP=m['AP'], **{'pt_AUC-ROC': pm['AUC_ROC'], 'pt_VUS-PR': pm['VUS_PR'],
                                 'pt_F1@alpha': prf(st > thr[al], pl)[2]}, 召回_FPR1=m['R1'], 召回_FPR5=m['R5'],
                                 测试正常拒绝率=float((1 - At[b])[~wl].mean()), 测试正常释放率=float(((1 - At[b]) * (Dt > 0))[~wl].mean()),
                                 测试异常释放率=float(((1 - At[b]) * (Dt > 0))[wl].mean())))
        for s0, s1 in segs(pl_all):
            r = seg_rows(base, SW, TH, REL, s0, s1, len(wl), {})
            if r:
                seg.append(r)
        pos += pos_rows(base, At, Dt, np.repeat(wl[:, None], Dt.shape[1], 1), d['test_bsz'])
        # 批起点敏感性（K0 的虚拟批；适配状态与振幅固定）
        bsz = d['test_bsz']; s0 = St['K0'].mean(1)
        for off in (64, 128, 192):
            ak = au.stream('test', None, offset=off); sk = (Rt + (1 - ak) * Dt).mean(1)
            sens.append(dict(base, 平移=off, 授权翻转单元比=float((ak != At['K0']).mean()), 分数改变窗口比=float((np.abs(sk - s0) > 1e-9 * np.maximum(1, np.abs(s0))).mean()),
                             AUPRC=wm(wl.astype(int), sk)['AUPRC'], AUPRC_原=wm(wl.astype(int), s0)['AUPRC'],
                             异常窗翻转比=float((ak != At['K0'])[wl].mean()), 正常窗翻转比=float((ak != At['K0'])[~wl].mean())))
    else:
        import summarize_perch as SP, summarize_perch_point as SPP
        from metrics import sliding_window
        PD = perch.split('=', 1)[1]; SP.PD = SPP.PD = PD; SPP._D.clear()
        y, ign, _ = SP.cell_labels(ds); te, X = SPP.dset(ds)
        ev = [c for c in range(te.shape[1]) if (te[:, c] == 1).any() and (te[:, c] == 0).any()]
        TH = {}
        for b in BR:
            thr = {al: np.percentile(Sv[b], 100 - al, axis=0) for al in ALPHAS}; TH[b] = thr[1.0]
            w, _ = SP.evaluate(St[b], y, ign, thr[1.0]); aps, vus = [], []
            for c in ev:
                k = ~ign[:, c]; aps.append(wm(y[k, c].astype(int), St[b][k, c])['AP'])
                lab = te[WIN - 1:, c]; kk = lab != -1
                try:
                    swc = max(1, sliding_window(X[:, c]))
                except Exception:
                    swc = WIN
                try:
                    vus.append(pt_metrics(St[b][kk, c], (lab[kk] == 1).astype(int), swc, {})['VUS_PR'])
                except Exception:
                    vus.append(np.nan)
            nm = np.stack([~ign[:, c] & ~y[:, c] for c in ev], 1)
            for al in ALPHAS:
                f1 = [prf(St[b][(te[WIN - 1:, c] != -1), c] > thr[al][c], te[WIN - 1:, c][te[WIN - 1:, c] != -1] == 1)[2] for c in ev]
                rows.append(dict(base_r, 分支=b, alpha=al, macro_AUPRC=w['macro_AUPRC'], macro_AP=float(np.mean(aps)), macro_AUROC=w['macro_AUROC'],
                                 **{'pt_VUS-PR': float(np.nanmean(vus)), 'pt_F1@alpha': float(np.mean(f1))},
                                 测试正常拒绝率=float((1 - At[b])[:, ev][nm].mean()), 测试正常释放率=float(((1 - At[b]) * (Dt > 0))[:, ev][nm].mean())))
        z = np.load(f'{PD}/{ds}.npz'); h = len(z['labels']) // 2
        for e in z['events']:
            c, s0, s1 = int(e[0]), int(e[1]) - h, int(e[2]) - h
            if c not in ev or s1 <= 0:
                continue
            r = seg_rows(dict(base, 通道=c), {b: St[b][:, c] for b in BR}, {b: TH[b][c] for b in BR},
                         {b: ((1 - At[b][:, c]) * (Dt[:, c] > 0)) for b in BR}, s0, s1, len(y), dict(类型=int(e[3]), 幅度档=int(e[4])))
            if r:
                seg.append(r)
    return rows, seg, pos, sens


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='screen'); ap.add_argument('--procs', type=int, default=20)
    a = ap.parse_args()
    tasks = json.load(open('/tmp/claude-1003/-data-datasets-zpz-warehouse-TSA/ce547208-d58b-44e1-b2cd-94fa9ec0e61d/scratchpad/tasks16.json'))
    if a.stage == 'screen':
        jobs = [(ds, ent, bb, 0, None) for ds, ent in SCREEN for bb in BBS] + [(ds, ent, bb, s, pc) for ds, ent, bb, s, pc in tasks if pc is not None and s == 0]
    else:
        jobs = [tuple(t) for t in tasks]
    R, G, P, Z = [], [], [], []
    with Pool(a.procs) as p:
        for r, g, q, z in p.imap_unordered(run_job, jobs, chunksize=1):
            R += r; G += g; P += q; Z += z
    for df, nm in ((R, '逐任务指标'), (G, '段响应'), (P, '批位置'), (Z, '批起点敏感性')):
        pd.DataFrame(df).to_csv(f'{HERE}/{nm}_{a.stage}.csv', index=False)
    print('jobs', len(jobs), 'rows', len(R), 'segs', len(G))


if __name__ == '__main__':
    main()
