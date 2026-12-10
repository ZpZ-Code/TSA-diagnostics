"""Step 15 在线对照分析（测试标签只在这里用于评价）：python analyze_cw.py → 逐任务指标.csv、逐任务状态与授权.csv（并追加配对效应到同一 summary）
逐任务指标.csv        每个（任务, 变体, α）：点级 AUROC / AUPRC / VUS-PR、F1@α、窗口级误报率 / 检出率
逐任务状态与授权.csv  每个（任务, 变体）：
  区分能力（在各变体自己的轨迹上；C0 中条件见证只记录不参与）
    单视角放行批（a=1、κ=0 的批 × 通道）数量与 p_b=1 比例：全正常批 vs 全异常批；批中位条件误差区分正常 / 异常的 AUROC
    窗口级：水平超带且原 G2 豁免的窗口 × 通道中 p_i=1 的比例：正常窗 vs 异常窗
  实际授权     跟随率与被条件见证拦下的跟随（a=1 而 follow=0）：全正常批 / 全异常批；评分豁免被撤销的比例：正常窗 / 异常窗
  持续段       段内跟随率、m 漂移（/sd0）、四分段超阈比例与 E、R/R0；恢复期正常窗误报
  正常适应     正常窗误报（α=1）及其中只由 E 造成的部分、正常窗 E>0
  成本         条件见证推理秒、测试流总秒"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_17_condwit/raw'
sys.path.insert(0, f'{T}/benchmark/code')
V = ['C0', 'C1', 'C2', 'C3']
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


def state(args):
    ds, ent, bb = args
    A = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)
    R0 = torch.cat([b['r0'] for b in A['rec']['test']]).double().mean(1).numpy()
    Z = {v: load(ds, ent, bb, v) for v in V}
    wl = Z['C0']['labels'].astype(int); nrm, ano = wl == 0, wl == 1; N = len(wl)
    nb = int(np.ceil(N / B)); frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
    cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批'))
    d_ = np.diff(np.concatenate([[0], ano.astype(int), [0]])); segs = [(a, b) for a, b in zip(np.where(d_ == 1)[0], np.where(d_ == -1)[0]) if b - a >= SEGMIN]
    rows = []
    for v, z in Z.items():
        s, val = z['test'].astype(np.float64), z['val'].astype(np.float64); thr = float(np.percentile(val, 99))
        a, kp, pb, fo = (z[k].numpy().astype(bool) for k in ('a', 'kappa', 'p_b', 'follow'))
        m, emed, sd0 = z['m'].numpy(), z['emed'].numpy(), z['sd0'].numpy()
        Rt, Et = z['R'].double().numpy(), z['E'].double().numpy()
        r = dict(数据集=ds, 骨干=bb, 变体=v, 持续段数=len(segs), 条件见证秒=z['t_cond'], 测试流秒=z['t_test'])
        sv = a & ~kp                                                      # 单视角放行（以原判决计）
        for c in ('全正常批', '全异常批'):
            k = (cls == c)[:, None] & sv
            r[f'单视角放行数_{c}'] = int(k.sum()); r[f'单视角放行中p_b_{c}'] = float(pb[k].mean()) if k.any() else np.nan
            kk = cls == c
            r[f'跟随率_{c}'] = float(fo[kk].mean()) if kk.any() else np.nan
            r[f'跟随被拦_{c}'] = float((a & ~fo)[kk].mean()) if kk.any() else np.nan
        kn, ka = (cls == '全正常批')[:, None] & sv, (cls == '全异常批')[:, None] & sv
        r['单视角放行_批中位误差AUROC'] = float(roc_auc_score(np.r_[np.zeros(kn.sum()), np.ones(ka.sum())], np.r_[emed[kn], emed[ka]])) if kn.sum() >= 5 and ka.sum() >= 5 else np.nan
        ex, pi = z['exempt_out'].numpy(), z['pi_out'].numpy()
        r['超带豁免中p_i_正常窗'] = float(pi[nrm].sum() / max(ex[nrm].sum(), 1e-12)); r['超带豁免中p_i_异常窗'] = float(pi[ano].sum() / max(ex[ano].sum(), 1e-12)) if ano.any() else np.nan
        r['超带豁免占比_正常窗'] = float(ex[nrm].mean()); r['超带豁免占比_异常窗'] = float(ex[ano].mean()) if ano.any() else np.nan
        rv = z['revoked'].numpy()
        r['豁免撤销_正常窗'] = float(rv[nrm].mean()) if v in ('C2', 'C3') else 0.0; r['豁免撤销_异常窗'] = float(rv[ano].mean()) if v in ('C2', 'C3') and ano.any() else 0.0
        acc = dict(段内跟随率=[], 段内跟随被拦=[], m漂移=[], 恢复期误报=[])
        q = {f'段内第{j + 1}四分段_{k}': [] for j in range(4) for k in ('超阈比例', 'E', 'R比R0')}
        for a_, b_ in segs:
            bs = [b for b in range(nb) if b * B >= a_ and (b + 1) * B <= b_]
            if len(bs) >= 2:
                acc['段内跟随率'].append(fo[bs].mean()); acc['段内跟随被拦'].append((a & ~fo)[bs].mean())
                acc['m漂移'].append(np.median(np.abs(m[bs[-1]] - m[bs[0]]) / sd0))
            post = np.arange(b_, min(N, b_ + POST * B)); post = post[nrm[post]]
            if len(post):
                acc['恢复期误报'].append((s[post] > thr).mean())
            qq = np.linspace(a_, b_, 5).astype(int)
            for j in range(4):
                sl = slice(qq[j], qq[j + 1])
                q[f'段内第{j + 1}四分段_超阈比例'].append(np.mean(s[sl] > thr)); q[f'段内第{j + 1}四分段_E'].append(np.median(Et[sl]))
                q[f'段内第{j + 1}四分段_R比R0'].append(np.median(Rt[sl] / np.maximum(R0[sl], 1e-12)))
        for k, x in {**acc, **q}.items():
            r[k] = float(np.mean(x)) if len(x) else np.nan
        r['正常窗误报率_α1'] = float((s[nrm] > thr).mean()); r['正常窗中E造成的误报'] = float(((s > thr) & (Rt <= thr))[nrm].mean())
        r['正常窗E大于0比例'] = float((Et[nrm] > 0).mean()); r['异常窗E大于0比例'] = float((Et[ano] > 0).mean()) if ano.any() else np.nan
        rows.append(r)
    return rows


def main():
    with Pool(int(os.environ.get('W', 20))) as p:
        st = p.map(state, TASKS)
        me = p.map(metrics, [(d, e, b, v) for d, e, b in TASKS for v in V])
    S = pd.DataFrame([r for x in st for r in x]); M = pd.DataFrame([r for x in me for r in x])
    S.to_csv(f'{HERE}/逐任务状态与授权.csv', index=False); M.to_csv(f'{HERE}/逐任务指标.csv', index=False)
    print('done', len(S), len(M))


if __name__ == '__main__':
    main()
