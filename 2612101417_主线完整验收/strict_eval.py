"""严格因果评测轨道（Step 16）。python strict_eval.py [--procs 40] → 严格轨道逐运行.csv（本目录）

与原评测口径的唯一区别：
  1. 点分数 = 以该点结尾的窗口的分数（窗口末端评分）。原口径取覆盖该点的全部窗口的平均，含最多 9 步前视。
     测试段前 9 个点没有以它们结尾的完整窗口，所有方法都不评测这 9 个点（不给它们任何分数，避免借用后续窗口）。
  2. TimesNet 的全部方法（NoTTA / M2N2 / CANDI / TAFAS / B5_14）用逐窗口独立推理重跑（benchmark/code/strict_tn.py），
     结果在 results/strict_tn/；其余骨干的窗口分数本身不依赖后续窗口，直接读原结果。
  3. 阈值：各方法沿用自己的规则，取验证窗口分数的 (100 − α) 分位（基线用 NoTTA 验证分数，B5_14 用自身验证分数）；
     严格口径下点分数就是窗口分数，阈值与被比较的分数同一口径。
指标（与主表同名）：
  公开集  win_AUPRC（窗口级，不受聚合影响）、pt_AUC-ROC、pt_VUS-PR、pt_F1@alpha（严格点分数）
  现场集  macro_AUROC、macro_AUPRC（逐通道窗口级）、pt_VUS-PR、pt_F1@alpha（逐通道严格点分数，再对可评通道平均）
B5_8 的评分用到本批后续窗口的整批振幅判决（G0），不满足严格因果，不进入本轨道。"""
import argparse, glob, hashlib, json, os, sys, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
sys.path.insert(0, f'{T}/benchmark/code')
RES, STRICT = f'{T}/results', f'{T}/results/strict_tn'
WIN, ALPHAS = 10, (0.5, 1.0, 5.0)
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
FIELD = [f'{n}_v33' for n in ['ClevelandCorral', 'Gugla', 'LSM-PS-MH', 'LSM-TN15', 'LSM-TT60']]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
TAGS = {bb: {m: t for m, t in pd.read_csv(f'{RES}/summary/all_runs_long_{bb}.csv').groupby('method').tag.first().items()} for bb in BBS}


def strict_points(win, n_points):
    """窗口末端评分：点 t（t ≥ WIN − 1）取以 t 结尾的窗口（第 t − WIN + 1 个）的分数 → 与点 WIN−1.. 对齐的序列"""
    assert len(win) == n_points - WIN + 1
    return win


def pt_metrics(ps, pl, sw, thr):
    import metrics                                              # noqa: F401  （把 TSB-AD 加入路径）
    from TSB_AD.evaluation.metrics import basic_metricor, generate_curve
    from metrics import prf
    out = dict(AUC_ROC=float(basic_metricor().metric_ROC(pl, ps)), VUS_PR=float(generate_curve(pl.astype(int), ps, int(sw), 'opt', 250)[-1]))
    out.update({f'F1_{al}': prf(ps > t, pl)[2] for al, t in thr.items()})
    return out


# ---------------- 公开集 ----------------
def pub_sources(ds, ent, bb, seed, extra):
    """→ [(方法, 测试窗口分数文件, {α: 阈值})]"""
    root = STRICT if bb == 'TIMESNET' else RES
    tail = f'{ds}/{bb}/seed{seed}/{ent}'
    nres = json.load(open(f'{root}/NoTTA/{tail}/result.json'))
    out = [('NoTTA', f'{root}/NoTTA/{tail}/test_scores.npy', {al: nres['thresholds'][str(al)] for al in ALPHAS})]
    for m in ('M2N2', 'CANDI', 'TAFAS'):
        for al in ALPHAS:
            d = f'{root}/{m}/{tail}/alpha{al}/{TAGS[bb][m]}'
            out.append((f'{m}@{al}', f'{d}/test_scores_w_tta.npy', {al: json.load(open(f'{d}/result.json'))['threshold']}))
    a14 = f'{STRICT}/A1/B5_14_arch' if bb == 'TIMESNET' else f'{RES}/A1/B5_14_arch'
    out.append(('B5_14', f'{a14}/{tail}/alpha1.0/B5_14/test_scores_w_tta.npy',
                {al: json.load(open(f'{a14}/{tail}/alpha{al}/B5_14/result.json'))['threshold'] for al in ALPHAS}))
    if bb != 'TIMESNET':                                         # 机制对照只在非 TimesNet 骨干上进入严格轨道
        for v in extra:
            d = f'{RES}/A1/B5_18_ablate/{tail}'
            out.append((v, f'{d}/alpha1.0/{v}/test_scores_w_tta.npy', {al: json.load(open(f'{d}/alpha{al}/{v}/result.json'))['threshold'] for al in ALPHAS}))
    return out


def pub_job(a):
    from sklearn.metrics import precision_recall_curve, auc
    ds, ent, bb, seed, extra = a
    nd = f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl_all = np.load(f'{nd}/point_labels.npy').astype(int); pl = pl_all[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    rows, cache = [], {}
    for meth, f, thr in pub_sources(ds, ent, bb, seed, extra):
        s = np.load(f).astype(np.float64)
        base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed, 方法=meth.split('@')[0])
        if not np.isfinite(s).all():
            rows += [dict(base, alpha=al, diverged=1) for al in thr]; continue
        key = hashlib.md5(s.tobytes()).hexdigest()
        if key not in cache:
            p, r, _ = precision_recall_curve(wl, s)
            cache[key] = dict(win_AUPRC=float(auc(r, p)), **pt_metrics(strict_points(s, len(pl_all)), pl, sw, {}))
        m = cache[key]
        from metrics import prf
        ps = strict_points(s, len(pl_all))
        for al, t in thr.items():
            rows.append(dict(base, alpha=al, diverged=0, **{'win_AUPRC': m['win_AUPRC'], 'pt_AUC-ROC': m['AUC_ROC'], 'pt_VUS-PR': m['VUS_PR'],
                                                            'pt_F1@alpha': prf(ps > t, pl)[2]}))
    return rows


# ---------------- 现场集 ----------------
def field_job(a):
    import summarize_perch as SP, summarize_perch_point as SPP
    from metrics import prf, sliding_window
    ds, bb, seed, extra = a
    SP.PD = SPP.PD = f'{T}/data/07_FieldV3/perch33_s{seed}'; SPP._D.clear()
    y, ign, _ = SP.cell_labels(ds); te, X = SPP.dset(ds)
    ev = [c for c in range(te.shape[1]) if (te[:, c] == 1).any() and (te[:, c] == 0).any()]
    SW = {}
    for c in ev:
        try: SW[c] = max(1, sliding_window(X[:, c]))
        except Exception: SW[c] = WIN
    root = STRICT if bb == 'TIMESNET' else RES
    tail = f'{ds}/{bb}/seed{seed}/{ds}'
    nval = np.load(f'{root}/NoTTA/{tail}/val_scores_ch.npy').astype(np.float64)
    bthr = {al: np.percentile(nval, 100 - al, axis=0) for al in ALPHAS}
    src = [('NoTTA', {al: f'{root}/NoTTA/{tail}/test_scores_ch.npy' for al in ALPHAS}, bthr)]
    for m in ('M2N2', 'CANDI', 'TAFAS'):
        src.append((m, {al: f'{root}/{m}/{tail}/alpha{al}/{TAGS[bb][m]}/test_scores_ch_w_tta.npy' for al in ALPHAS}, bthr))
    a14 = f'{STRICT}/A1/B5_14_arch' if bb == 'TIMESNET' else f'{RES}/A1/B5_14_arch'
    v14 = np.load(f'{a14}/{tail}/alpha1.0/B5_14/val_scores_ch.npy').astype(np.float64)
    src.append(('B5_14', {al: f'{a14}/{tail}/alpha{al}/B5_14/test_scores_ch_w_tta.npy' for al in ALPHAS}, {al: np.percentile(v14, 100 - al, axis=0) for al in ALPHAS}))
    if bb != 'TIMESNET':
        for v in extra:
            d = f'{RES}/A1/B5_18_ablate/{tail}'
            vv = np.load(f'{d}/alpha1.0/{v}/val_scores_ch.npy').astype(np.float64)
            src.append((v, {al: f'{d}/alpha{al}/{v}/test_scores_ch_w_tta.npy' for al in ALPHAS}, {al: np.percentile(vv, 100 - al, axis=0) for al in ALPHAS}))
    rows, cache = [], {}
    for meth, files, thr in src:
        for al in ALPHAS:
            s = np.load(files[al]).astype(np.float64)
            base = dict(集=ds, 实体=ds, 骨干=bb, 种子=seed, 方法=meth, alpha=al)
            if not np.isfinite(s).all():
                rows.append(dict(base, diverged=1)); continue
            key = hashlib.md5(s.tobytes()).hexdigest()
            if key not in cache:
                w, _ = SP.evaluate(s, y, ign, thr[al]); per = {}
                for c in ev:
                    lab = te[WIN - 1:, c]; k = lab != -1
                    ps = strict_points(s[:, c], len(te))[k]; plc = (lab[k] == 1).astype(int)
                    try: per[c] = pt_metrics(ps, plc, SW[c], {})
                    except Exception: per[c] = dict(AUC_ROC=np.nan, VUS_PR=np.nan)
                cache[key] = (w['macro_AUROC'], w['macro_AUPRC'], per)
            wa, wp, per = cache[key]
            f1 = []
            for c in ev:
                lab = te[WIN - 1:, c]; k = lab != -1
                ps = strict_points(s[:, c], len(te))[k]; f1.append(prf(ps > thr[al][c], lab[k] == 1)[2])
            rows.append(dict(base, diverged=0, macro_AUROC=wa, macro_AUPRC=wp, **{'pt_VUS-PR': float(np.nanmean([per[c]['VUS_PR'] for c in ev])),
                                                                                  'pt_F1@alpha': float(np.mean(f1))}))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=40); ap.add_argument('--extra', default='F2A3,F1A3,F2A2,W1,P1,P2')
    ap.add_argument('--only', default='')
    ap.add_argument('--bbs', default='', help='逗号分隔的骨干子集（分批评测，事后合并）')
    a = ap.parse_args()
    extra = [v for v in a.extra.split(',') if v]
    tasks = json.load(open(os.environ.get('TASKS16', '/tmp/claude-1003/-data-datasets-zpz-warehouse-TSA/ce547208-d58b-44e1-b2cd-94fa9ec0e61d/scratchpad/tasks16.json')))
    pj = [(ds, ent, bb, s, extra) for ds, ent, bb, s, pc in tasks if pc is None]
    fj = [(ds, bb, s, extra) for ds, ent, bb, s, pc in tasks if pc is not None]
    if a.only:
        pj = [j for j in pj if j[0] == a.only]; fj = [j for j in fj if j[0] == a.only]
    if a.bbs:
        keep = set(a.bbs.split(','))
        pj = [j for j in pj if j[2] in keep]; fj = [j for j in fj if j[1] in keep]
    rows = []
    with Pool(a.procs) as p:
        for r in p.imap_unordered(field_job, fj, chunksize=1):
            rows += r
        for r in p.imap_unordered(pub_job, pj, chunksize=1):
            rows += r
    pd.DataFrame(rows).to_csv(f'{HERE}/严格轨道逐运行{"_" + a.only if a.only else ""}{"_" + a.bbs.replace(",", "-") if a.bbs else ""}.csv', index=False)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
