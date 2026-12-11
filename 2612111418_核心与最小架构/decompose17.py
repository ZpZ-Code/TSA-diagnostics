"""Step 17 离线分解（不重跑任何方法，只读 Step 16 及以前的导出）。python decompose17.py [--procs 16]

依据（已逐值核对，见报告 §1.1）：B5_14 的评分 S = mean_c[R_c + (1 − ã_c)·dl²_c]。
  - P2（M = I, o = 0）的 R 就是冻结骨干在原始坐标下的重构残差，与 NoTTA 分数逐窗口相同（dl² = 0 的窗口比值恰为 1）；
  - 跟随器 m、sd、振幅区间与 ã 只由原始数据和授权决定，与坐标适配无关，所以 P2、P1、B5_14 的水平证据项 E 逐窗口相同；
  - B5_8 与 B5_14 的 R 相同，只差评分授权（G0 整批判决 / G2 前缀判决）。
于是逐窗口（现场集逐通道）可严格分解：
  E    = P2 − NoTTA                  水平证据项（G2 豁免后）
  R14  = B5_14 − E                   坐标适配（offset + 保序流）后的残差
  RP1  = P1 − E                      只有 offset 的残差
  E0   = B5_8 − R14                  G0 豁免下的水平证据项
输出（本目录）：
  逐运行分解指标.csv   每个运行 × 分数成分的指标（公开：窗口 AUPRC/AUROC；现场：逐通道宏平均）与 α=1 误报 / 检出归因
  异常段检出.csv       每个异常段（公开：按点标签切段；现场：注入事件，带类型与幅度档）在各成分下的检出（窗口末点落在段内的窗口取最大分数 / 阈值）
测试标签只用于离线评测。"""
import argparse, glob, json, os, sys, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'; RES = f'{T}/results'
sys.path.insert(0, f'{T}/benchmark/code')
WIN, AL = 10, 1.0
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
FIELD = [f'{n}_v33' for n in ['ClevelandCorral', 'Gugla', 'LSM-PS-MH', 'LSM-TN15', 'LSM-TT60']]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
CTRL = ['F1A3', 'F2A2', 'F2A3', 'W1']
POS = lambda e, ref: e > 1e-3 * np.abs(ref) + 1e-12    # 水平证据项为正（P2 与 NoTTA 两套代码的浮点差异相对 ≤ 2e-4，取 1e-3 为容差）
TYPE_NAMES = {1: '尖峰', 2: '平移', 3: '漂移', 4: '噪声增大', 5: '卡死', 6: '增益', 7: '脱钩'}


def ap_auc(y, s):
    from sklearn.metrics import precision_recall_curve, auc, roc_auc_score
    if y.min() == y.max() or not np.isfinite(s).all():
        return np.nan, np.nan
    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p)), float(roc_auc_score(y, s))


def segments(lab):
    """连续标 1 的段 → [(起, 止(不含))]"""
    d = np.diff(np.concatenate([[0], (lab == 1).astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def std_test(ds, ent):
    """与 B5_14 / 基线相同的切分、降采样、训练段标准化 → 标准化后的测试段 (n, C)"""
    sys.path.insert(0, f'{T}/baselines/A1/B5_14_arch')
    from core.data import load_raw, downsample, TRAIN_RATIO
    from sklearn.preprocessing import StandardScaler
    tr, te, _ = load_raw(ds, ent)
    n = int(len(tr) * TRAIN_RATIO); tr = tr[:n]
    if ds == 'SWaT':
        tr, te = downsample(tr, 5), downsample(te, 5)
    return StandardScaler().fit(tr).transform(te)


# ---------------- 公开集 ----------------
def pub_job(a):
    ds, ent, bb, seed = a
    tail = f'{ds}/{bb}/seed{seed}/{ent}'
    nd = f'{RES}/NoTTA/{tail}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)
    L = lambda f: np.load(f).astype(np.float64)
    thr = lambda d: json.load(open(f'{d}/result.json'))['threshold']
    S = {'NoTTA': L(f'{nd}/test_scores.npy')}
    TH = {'NoTTA': json.load(open(f'{nd}/result.json'))['thresholds'][str(AL)]}
    d = f'{RES}/A1/B5_14_arch/{tail}/alpha{AL}/B5_14'; S['B5_14'] = L(f'{d}/test_scores_w_tta.npy'); TH['B5_14'] = thr(d)
    d = f'{RES}/A1/B5_8_leanfix/{tail}/alpha{AL}/B5_8'; S['B5_8'] = L(f'{d}/test_scores_w_tta.npy'); TH['B5_8'] = thr(d)
    for v in ['P1', 'P2'] + CTRL:
        d = f'{RES}/A1/B5_18_ablate/{tail}/alpha{AL}/{v}'; S[v] = L(f'{d}/test_scores_w_tta.npy'); TH[v] = thr(d)
    E = S['P2'] - S['NoTTA']; S['E'] = E; S['R14'] = S['B5_14'] - E; S['RP1'] = S['P1'] - E; S['E0'] = S['B5_8'] - S['R14']
    chk = dict(E_min_rel=float((E / np.maximum(np.abs(S['NoTTA']), 1e-12)).min()), E0_min_rel=float((S['E0'] / np.maximum(np.abs(S['R14']), 1e-12)).min()), E_pos_frac=float(POS(E, S['NoTTA']).mean()))
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed)
    rows = []
    nrm, ano = wl == 0, wl == 1
    for k, s in S.items():
        ap, roc = ap_auc(wl, s)
        r = dict(base, 成分=k, AUPRC=ap, AUROC=roc)
        if k in TH:
            f = s > TH[k]; r.update(误报率=float(f[nrm].mean()), 检出率=float(f[ano].mean()))
        rows.append(r)
    # α=1 归因：B5_14（G2）与 B5_8（G0）的告警中，只靠 R14 是否已经过阈值
    for meth, ek in (('B5_14', 'E'), ('B5_8', 'E0')):
        t = TH[meth]; f = S[meth] > t; byR = S['R14'] > t
        rows.append(dict(base, 成分=f'归因_{meth}', 误报率=float(f[nrm].mean()), 检出率=float(f[ano].mean()),
                         误报中E致=float((f & ~byR)[nrm].sum() / max(1, f[nrm].sum())), 检出中E致=float((f & ~byR)[ano].sum() / max(1, f[ano].sum())),
                         E正窗口占比_正常=float(POS(S[ek], S['R14'])[nrm].mean()), E正窗口占比_异常=float(POS(S[ek], S['R14'])[ano].mean()), **chk))
    # 异常段
    X = std_test(ds, ent); seg = []
    nW = len(wl)
    for s0, s1 in segments(pl):
        w0, w1 = max(0, s0 - (WIN - 1)), min(nW, s1 - (WIN - 1))
        if w1 <= w0:
            continue
        pre = X[max(0, s0 - 64):s0]; ref = np.median(pre, 0) if len(pre) >= 8 else np.median(X[:max(8, s0)], 0)
        lvl = np.abs(X[s0:s1].mean(0) - ref)                                     # 段均值相对段前 64 点中位数（训练 sd 单位）
        r = dict(base, 起点=int(s0), 长度=int(s1 - s0), 水平偏移_最大通道=float(lvl.max()), 水平偏移_通道中位=float(np.median(lvl)))
        for k in ('NoTTA', 'B5_14', 'B5_8', 'P1', 'P2', 'R14', 'RP1'):
            ref_t = TH.get(k, TH['B5_14'])
            r[f'检出_{k}'] = int(S[k][w0:w1].max() > ref_t)
            r[f'段内告警比_{k}'] = float((S[k][w0:w1] > ref_t).mean())
        r['E均值'] = float(S['E'][w0:w1].mean()); r['E0均值'] = float(S['E0'][w0:w1].mean())
        r['G2豁免而G0未豁免窗比'] = float((POS(S['E0'][w0:w1], S['R14'][w0:w1]) & ~POS(S['E'][w0:w1], S['R14'][w0:w1])).mean())
        r['G0豁免而G2未豁免窗比'] = float((POS(S['E'][w0:w1], S['R14'][w0:w1]) & ~POS(S['E0'][w0:w1], S['R14'][w0:w1])).mean())
        seg.append(r)
    return rows, seg


# ---------------- 现场集 ----------------
def field_job(a):
    import summarize_perch as SP
    ds, bb, seed = a
    PD = f'{T}/data/07_FieldV3/perch33_s{seed}'; SP.PD = PD
    y, ign, _ = SP.cell_labels(ds)
    z = np.load(f'{PD}/{ds}.npz'); h = len(z['labels']) // 2
    tail = f'{ds}/{bb}/seed{seed}/{ds}'
    L = lambda f: np.load(f).astype(np.float64)
    pct = lambda v: np.percentile(v, 100 - AL, axis=0)
    nd = f'{RES}/NoTTA/{tail}'
    S = {'NoTTA': L(f'{nd}/test_scores_ch.npy')}; TH = {'NoTTA': pct(L(f'{nd}/val_scores_ch.npy'))}
    for k, d in (('B5_14', f'{RES}/A1/B5_14_arch/{tail}/alpha{AL}/B5_14'), ('B5_8', f'{RES}/A1/B5_8_leanfix/{tail}/alpha{AL}/B5_8')):
        S[k] = L(f'{d}/test_scores_ch_w_tta.npy'); TH[k] = pct(L(f'{d}/val_scores_ch.npy'))
    for v in ['P1', 'P2'] + CTRL:
        d = f'{RES}/A1/B5_18_ablate/{tail}/alpha{AL}/{v}'; S[v] = L(f'{d}/test_scores_ch_w_tta.npy'); TH[v] = pct(L(f'{d}/val_scores_ch.npy'))
    vE = L(f'{RES}/A1/B5_18_ablate/{tail}/alpha{AL}/P2/val_scores_ch.npy') - L(f'{nd}/val_scores_ch.npy')
    E = S['P2'] - S['NoTTA']; S['E'] = E; S['R14'] = S['B5_14'] - E; S['RP1'] = S['P1'] - E; S['E0'] = S['B5_8'] - S['R14']
    chk = dict(E_min_rel=float((E / np.maximum(np.abs(S['NoTTA']), 1e-12)).min()), E0_min_rel=float((S['E0'] / np.maximum(np.abs(S['R14']), 1e-12)).min()), E_pos_frac=float(POS(E, S['NoTTA']).mean()),
               valE_pos_frac=float(POS(vE, L(f'{nd}/val_scores_ch.npy')).mean()))
    base = dict(集=ds, 实体=ds, 骨干=bb, 种子=seed)
    ev = [c for c in range(y.shape[1]) if y[:, c].any() and (~y[:, c] & ~ign[:, c]).any()]
    rows = []
    for k, s in S.items():
        aps, rocs, fa, de = [], [], [], []
        for c in ev:
            k_ = ~ign[:, c]; ap, roc = ap_auc(y[k_, c].astype(int), s[k_, c]); aps.append(ap); rocs.append(roc)
            if k in TH:
                f = s[:, c] > TH[k][c]; fa.append(f[k_ & ~y[:, c]].mean()); de.append(f[y[:, c]].mean())
        r = dict(base, 成分=k, AUPRC=float(np.nanmean(aps)), AUROC=float(np.nanmean(rocs)))
        if fa:
            r.update(误报率=float(np.mean(fa)), 检出率=float(np.mean(de)))
        rows.append(r)
    for meth, ek in (('B5_14', 'E'), ('B5_8', 'E0')):
        fe = fn_ = fa_e = de_e = 0; npos = []; apos = []
        for c in ev:
            k_ = ~ign[:, c]; t = TH[meth][c]; f = S[meth][:, c] > t; byR = S['R14'][:, c] > t
            nm, an = k_ & ~y[:, c], y[:, c]
            fe += f[nm].sum(); fa_e += (f & ~byR)[nm].sum(); fn_ += f[an].sum(); de_e += (f & ~byR)[an].sum()
            pe = POS(S[ek][:, c], S['R14'][:, c]); npos.append(pe[nm].mean()); apos.append(pe[an].mean())
        rows.append(dict(base, 成分=f'归因_{meth}', 误报中E致=float(fa_e / max(1, fe)), 检出中E致=float(de_e / max(1, fn_)),
                         E正窗口占比_正常=float(np.mean(npos)), E正窗口占比_异常=float(np.mean(apos)), **chk))
    # 注入事件（events: 通道, 起点, 终点(不含), 类型, 幅度档, 符号, 增益×10, 脱钩起点；坐标为全序列行号）
    seg = []; nW = S['NoTTA'].shape[0]
    for e in z['events']:
        c, s0, s1, ty, amp = int(e[0]), int(e[1]) - h, int(e[2]) - h, int(e[3]), int(e[4])
        if c not in ev or s1 <= 0:
            continue
        w0, w1 = max(0, s0 - (WIN - 1)), min(nW, s1 - (WIN - 1))
        if w1 <= w0:
            continue
        r = dict(base, 通道=c, 起点=s0, 长度=s1 - s0, 类型=TYPE_NAMES.get(ty, str(ty)), 幅度档=amp)
        for k in ('NoTTA', 'B5_14', 'B5_8', 'P1', 'P2', 'R14', 'RP1', 'F2A3'):
            t = TH.get(k, TH['B5_14'])[c]
            r[f'检出_{k}'] = int(S[k][w0:w1, c].max() > t)
            r[f'段内告警比_{k}'] = float((S[k][w0:w1, c] > t).mean())
        r['E均值'] = float(S['E'][w0:w1, c].mean()); r['E0均值'] = float(S['E0'][w0:w1, c].mean())
        seg.append(r)
    return rows, seg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=16); a = ap.parse_args()
    tasks = json.load(open(os.environ.get('TASKS16', '/tmp/claude-1003/-data-datasets-zpz-warehouse-TSA/ce547208-d58b-44e1-b2cd-94fa9ec0e61d/scratchpad/tasks16.json')))
    pj = [(ds, ent, bb, s) for ds, ent, bb, s, pc in tasks if pc is None]
    fj = [(ds, bb, s) for ds, ent, bb, s, pc in tasks if pc is not None]
    R, G = [], []
    with Pool(a.procs) as p:
        for r, g in p.imap_unordered(field_job, fj, chunksize=1):
            R += r; G += g
        for r, g in p.imap_unordered(pub_job, pj, chunksize=1):
            R += r; G += g
    pd.DataFrame(R).to_csv(f'{HERE}/逐运行分解指标.csv', index=False)
    pd.DataFrame(G).to_csv(f'{HERE}/异常段检出.csv', index=False)
    print('runs', len(pj) + len(fj), 'rows', len(R), 'segments', len(G))


if __name__ == '__main__':
    main()
