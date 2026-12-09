"""Step 10 在线对照分析：python analyze_rk.py → 逐任务指标.csv、逐任务授权与对齐.csv
  逐任务指标.csv       每个（任务, 变体 D0/D1/D2, α）一行：主表口径点级 AUROC / AUPRC / VUS-PR / F1@α、窗口误报率 / 检出率、召回@误报1%、
                       持续异常段（≥ 512 窗）四分段超验证 99 分位比例。
  逐任务授权与对齐.csv 每个（任务, 变体）一行：保序流学习授权比例（全部 / 全正常批 / 混合批 / 全异常批 / 持续段内 / 含批内平坦通道的批）、
                       正常对齐（测试正常窗口 R 的中位数：相对 D0、相对未适应骨干 R0[Step 5 导出]）、持续段内 R 的四分段衰减、阈值 τ。
  批类别按窗口标签（事后诊断）；公开数据集无通道级标签，不做通道级归因。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_12_rankwit/raw'
sys.path.insert(0, f'{T}/benchmark/code')
ALPHAS = (0.5, 1.0, 5.0); B = 256


def task(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb = args
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    A = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)
    R0 = torch.cat([b['r0'] for b in A['rec']['test']]).double().mean(1).numpy()
    Z = {v: torch.load(f'{RAW}/{v}/{ds}_{ent}_{bb}.pt', weights_only=False) for v in ('D0', 'D1', 'D2') if os.path.isfile(f'{RAW}/{v}/{ds}_{ent}_{bb}.pt')}
    wl = Z['D0']['labels'].astype(int); nrm, ano = wl == 0, wl == 1
    nb = int(np.ceil(len(wl) / B)); frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
    cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批')); wcls = np.repeat(cls, B)[:len(wl)]
    dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
    segs = [(a, b) for a, b in zip(st, en) if b - a >= 512]
    inseg = np.zeros(len(wl), bool)
    for a, b in segs:
        inseg[a:b] = True
    mrows, srows = [], []
    Rn0 = np.median(Z['D0']['R_test'].double().numpy()[nrm])
    for v, z in Z.items():
        s, val = z['test'].astype(np.float64), z['val'].astype(np.float64)
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        seg = {}
        if segs:
            t99 = np.percentile(val, 99)
            for j in range(4):
                seg[f'持续段第{j + 1}四分段超验证99比例'] = float(np.mean([(s[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]] > t99).mean() for a, b in segs]))
        base = dict(数据集=ds, 骨干=bb, 变体=v, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                    **{'召回@误报1%': float((s[ano] > np.quantile(s[nrm], 0.99)).mean())}, 持续段数=len(segs), **seg)
        for al in ALPHAS:
            thr = float(np.percentile(val, 100 - al))
            mrows.append(dict(**base, alpha=al, 点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean())))
        au = z['auth'].numpy().astype(float); Rt = z['R_test'].double().numpy()
        flatb = np.repeat(np.array(z['flat']) > 0, B)[:len(wl)]
        r = dict(数据集=ds, 骨干=bb, 变体=v, τ=z['tau'], τ_D0=z['tau_D0'], 授权比例=float(au.mean()),
                 **{f'授权比例_{c}': float(au[wcls == c].mean()) if (wcls == c).any() else np.nan for c in ('全正常批', '混合批', '全异常批')},
                 授权比例_持续段内=float(au[inseg].mean()) if inseg.any() else np.nan,
                 含平坦通道批比例=float(np.mean(np.array(z['flat']) > 0)), 授权比例_含平坦通道批=float(au[flatb].mean()) if flatb.any() else np.nan,
                 授权比例_含平坦通道批_全异常=float(au[flatb & (wcls == '全异常批')].mean()) if (flatb & (wcls == '全异常批')).any() else np.nan,
                 正常窗R中位数=float(np.median(Rt[nrm])), 正常窗R中位比_相对D0=float(np.median(Rt[nrm]) / Rn0),
                 正常窗R中位比_相对未适应R0=float(np.median(Rt[nrm] / np.maximum(R0[nrm], 1e-12))),
                 异常窗R中位比_相对未适应R0=float(np.median(Rt[ano] / np.maximum(R0[ano], 1e-12))) if ano.any() else np.nan)
        if segs:
            for j in range(4):
                r[f'持续段第{j + 1}四分段_R中位比_相对R0'] = float(np.mean([np.median(Rt[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]] /
                                                                           np.maximum(R0[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]], 1e-12)) for a, b in segs]))
        srows.append(r)
    return mrows, srows


def main():
    tasks = []
    for f in sorted(glob.glob(f'{RAW}/D0/*.pt')):
        name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
        tasks.append((ds, ent, bb))
    with Pool(int(os.environ.get('W', 20))) as p:
        res = p.map(task, tasks)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(f'{HERE}/逐任务指标.csv', index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(f'{HERE}/逐任务授权与对齐.csv', index=False)
    print('tasks', len(tasks))


if __name__ == '__main__':
    main()
