"""Step 14 离线分析（测试标签只在这里用于评价）：python analyze_nca.py → 逐任务指标.csv、逐任务状态与授权.csv、配对效应.csv

逐任务指标.csv        每个（任务, 变体, α）：点级 AUROC / AUPRC / VUS-PR、F1@α（主表口径）、窗口级误报率与检出率
逐任务状态与授权.csv  每个（任务, 变体）：
  h 放行率           全正常批 / 混合批 / 全异常批 / 持续段内
  实际更新率         跟随 / 扩展在三类批上的比例（批 × 通道）
  被拦下的动作       原判决放行（a=1 或 κ=1）而实际未更新的比例：全正常批上即"不必要的适应抑制"
  越过确认参照的继承  跟随中 a*=0 的比例（动态区间放行了确认区间外的振幅）、扩展中 κ*=0 的比例（动态 m 放行了确认带外的水平）
  确认参照写入        h=1 且有动作的批 × 通道比例，全异常批上即"确认参照被污染"
  动态与确认的差距    |m − m*|/sd0（逐批通道中位的全程中位与终值）、区间宽度差（动态 − 确认，对数振幅，终值）
  持续段共同漂移      同 Step 13：以段起点状态为反事实参照的"区间放行跟随""跟随放行扩展""双向放行通道"、m 漂移、区间加宽
  持续段证据          四分段 R/R0、E、超阈比例；恢复期（段后 4 批）正常窗误报
  正常适应            正常窗 R/R0 中位、正常窗 E>0、正常窗误报率（α=1）及其中只由 E 造成的部分
  ω 是否与 N0 逐窗口相同
配对效应.csv          每个（任务, α, 指标, 对比）：N2−N0、N1−N0、N2−N1"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_16_nca/raw'
sys.path.insert(0, f'{T}/benchmark/code')
V = ['N0', 'N1', 'N2']
ALPHAS = (0.5, 1.0, 5.0); B = 256; SEGMIN = 512; POST = 4
TASKS = [(d, e, b) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'))
         for b in ('MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER')]


def load(ds, ent, bb, v):
    return torch.load(f'{RAW}/{v}/{ds}_{ent}_{bb}.pt', weights_only=False)


def metrics(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb, v = args
    z = load(ds, ent, bb, v)
    pl = np.load(f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    s, val = z['test'].astype(np.float64), z['val'].astype(np.float64); wl = z['labels'].astype(int)
    ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
    rows = []
    for al in ALPHAS:
        thr = float(np.percentile(val, 100 - al))
        rows.append(dict(数据集=ds, 骨干=bb, 变体=v, alpha=al, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                         点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[wl == 0] > thr).mean()), 检出率=float((s[wl == 1] > thr).mean())))
    return rows


def segments(ano):
    d = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a, b) for a, b in zip(st, en) if b - a >= SEGMIN]


def rate(x, k):
    return float(x[k].mean()) if k.any() and x[k].size else np.nan


def state(args):
    ds, ent, bb = args
    A = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)
    R0 = torch.cat([b['r0'] for b in A['rec']['test']]).double().mean(1).numpy()
    Z = {v: load(ds, ent, bb, v) for v in V}
    wl = Z['N0']['labels'].astype(int); nrm, ano = wl == 0, wl == 1; N = len(wl)
    nb = int(np.ceil(N / B)); frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
    cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批'))
    segs = segments(ano)
    inseg_b = np.zeros(nb, bool)
    for a_, b_ in segs:
        for b in range(nb):
            if b * B >= a_ and (b + 1) * B <= b_:
                inseg_b[b] = True
    om0 = Z['N0']['omega'].numpy()
    rows = []
    for v, z in Z.items():
        s, val = z['test'].astype(np.float64), z['val'].astype(np.float64); thr = float(np.percentile(val, 99))
        g = {k: z[k].numpy() for k in ('h', 'a', 'kappa', 'a_star', 'kappa_star', 'follow', 'admit', 'm', 'sd', 'm_star', 'vlo', 'vhi', 'vs_lo', 'vs_hi', 'vm', 'level')}
        h = g['h'].astype(bool); H = np.repeat(h[:, None], g['a'].shape[1], 1)
        fo, ad, a, kp, as_, ks = (g[k].astype(bool) for k in ('follow', 'admit', 'a', 'kappa', 'a_star', 'kappa_star'))
        zc, sd0 = z['z'].numpy(), z['sd0'].numpy()
        Rt, Et, om = z['R'].double().numpy(), z['E'].double().numpy(), z['omega'].numpy()
        r = dict(数据集=ds, 骨干=bb, 变体=v, 持续段数=len(segs), h放行率=float(h.mean()), h放行率_持续段内=float(h[inseg_b].mean()) if inseg_b.any() else np.nan)
        for c in ('全正常批', '混合批', '全异常批'):
            k = cls == c
            r[f'h放行率_{c}'] = float(h[k].mean()) if k.any() else np.nan
            r[f'跟随率_{c}'] = rate(fo, k); r[f'扩展率_{c}'] = rate(ad, k)
            r[f'跟随被拦_{c}'] = rate(a & ~fo, k); r[f'扩展被拦_{c}'] = rate(kp & ~ad, k)
            r[f'跟随越过确认_{c}'] = float((fo & ~as_)[k].sum() / max(1, fo[k].sum())) if k.any() else np.nan
            r[f'扩展越过确认_{c}'] = float((ad & ~ks)[k].sum() / max(1, ad[k].sum())) if k.any() else np.nan
            r[f'确认写入_{c}'] = rate((fo | ad) & H, k)
        r['跟随率'] = float(fo.mean()); r['扩展率'] = float(ad.mean())
        dm = np.median(np.abs(g['m'] - g['m_star']) / sd0, 1)
        r['m与m星差_全程中位'] = float(np.median(dm)); r['m与m星差_终值'] = float(dm[-1])
        r['区间宽度差_终值'] = float(((g['vhi'][-1] - g['vlo'][-1]) - (g['vs_hi'][-1] - g['vs_lo'][-1])).mean())
        r['区间宽度增量_终值'] = float(((g['vhi'][-1] - g['vlo'][-1]) - (z['v_hi'].numpy() - z['v_lo'].numpy())).mean())
        r['确认区间宽度增量_终值'] = float(((g['vs_hi'][-1] - g['vs_lo'][-1]) - (z['v_hi'].numpy() - z['v_lo'].numpy())).mean())
        acc = dict(区间放行跟随=[], 跟随放行扩展=[], 双向放行通道=[], m漂移=[], 区间加宽=[], 段内跟随率=[], 段内扩展率=[], 段内确认写入=[], 恢复期误报=[])
        q = {f'段内第{j + 1}四分段_{k}': [] for j in range(4) for k in ('R比R0', 'E', '超阈比例')}
        for a_, b_ in segs:
            bs = [b for b in range(nb) if b * B >= a_ and (b + 1) * B <= b_]
            if len(bs) >= 2:
                s0, e0 = bs[0], bs[-1]
                Vlo, Vhi, ms = g['vlo'][s0], g['vhi'][s0], g['m'][s0]
                acf = np.stack([(g['vm'][b] >= Vlo) & (g['vm'][b] <= Vhi) for b in bs])
                kcf = np.stack([np.abs(g['level'][b] - ms) <= zc * g['sd'][b] for b in bs])
                F, Ad = fo[bs], ad[bs]
                e1 = F & ~acf; e2 = Ad & ~kcf
                acc['区间放行跟随'].append(e1.mean()); acc['跟随放行扩展'].append(e2.mean()); acc['双向放行通道'].append((e1.any(0) & e2.any(0)).mean())
                acc['m漂移'].append(np.median(np.abs(g['m'][e0] - ms) / sd0)); acc['区间加宽'].append(((g['vhi'][e0] - g['vlo'][e0]) - (Vhi - Vlo)).mean())
                acc['段内跟随率'].append(F.mean()); acc['段内扩展率'].append(Ad.mean()); acc['段内确认写入'].append(((F | Ad) & H[bs]).mean())
            post = np.arange(b_, min(N, b_ + POST * B)); post = post[nrm[post]]
            if len(post):
                acc['恢复期误报'].append((s[post] > thr).mean())
            qq = np.linspace(a_, b_, 5).astype(int)
            for j in range(4):
                sl = slice(qq[j], qq[j + 1])
                q[f'段内第{j + 1}四分段_R比R0'].append(np.median(Rt[sl] / np.maximum(R0[sl], 1e-12)))
                q[f'段内第{j + 1}四分段_E'].append(np.median(Et[sl])); q[f'段内第{j + 1}四分段_超阈比例'].append(np.mean(s[sl] > thr))
        for k, x in {**acc, **q}.items():
            r[k] = float(np.mean(x)) if len(x) else np.nan
        r['正常窗R比R0中位'] = float(np.median(Rt[nrm] / np.maximum(R0[nrm], 1e-12)))
        r['正常窗E大于0比例'] = float((Et[nrm] > 0).mean()); r['异常窗E大于0比例'] = float((Et[ano] > 0).mean()) if ano.any() else np.nan
        r['正常窗误报率_α1'] = float((s[nrm] > thr).mean()); r['正常窗中E造成的误报'] = float(((s > thr) & (Rt <= thr))[nrm].mean())
        r['ω与N0逐窗口相同'] = bool(np.array_equal(om, om0))
        rows.append(r)
    return rows


def main():
    with Pool(int(os.environ.get('W', 20))) as p:
        st = p.map(state, TASKS)
        me = p.map(metrics, [(d, e, b, v) for d, e, b in TASKS for v in V])
    S = pd.DataFrame([r for x in st for r in x]); M = pd.DataFrame([r for x in me for r in x])
    S.to_csv(f'{HERE}/逐任务状态与授权.csv', index=False); M.to_csv(f'{HERE}/逐任务指标.csv', index=False)
    rows = []
    for al in ALPHAS:
        X = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        mets = ('点F1_alpha', '误报率', '检出率') if al != 1.0 else ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha', '误报率', '检出率')
        for ds, ent, bb in TASKS:
            for met in mets:
                for p1, p2 in (('N2', 'N0'), ('N1', 'N0'), ('N2', 'N1')):
                    rows.append(dict(数据集=ds, 骨干=bb, alpha=al, 指标=met, 对比=f'{p1}−{p2}', 值=float(X.loc[(ds, bb, p1), met] - X.loc[(ds, bb, p2), met])))
    pd.DataFrame(rows).to_csv(f'{HERE}/配对效应.csv', index=False)
    print('done', len(S), len(M), len(rows))


if __name__ == '__main__':
    main()
