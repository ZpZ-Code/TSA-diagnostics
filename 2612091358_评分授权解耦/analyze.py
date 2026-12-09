"""评分授权解耦：由 G0 在线运行的导出分量离线组合 G0 / G1 / G2，计算指标与诊断量；核对在线验证运行。

  python analyze.py
输入 results/decouple_2612091358/raw/*_G0.pt（20 个任务）与 *_G1.pt / *_G2.pt（4 个任务的在线验证）。
输出（本目录）：逐任务数据.csv —— 每个（任务, 组, α）一行：
  - 主表口径指标：window AUPRC（窗口级）；点级 AUROC、VUS-PR、F1@α 用基准的 point_scores（每点取覆盖它的全部窗口的平均，
    含该点之后最多 9 步结束的窗口）；
  - 窗口末点口径的点级指标（"原生"）：每点只取以该点为末点的窗口分数；测试段最前 9 个点没有以它们结尾的窗口，取第 0 个窗口的分数；
  - 窗口级误报率（正常窗口超阈比例）、检出率（异常窗口超阈比例），阈值 = 本组自己的验证分数的 (100−α) 分位；
  - 评分授权与 G0 的差异比例（逐窗口逐通道），水平证据项在正常 / 异常窗口上的均值与非零比例。
指标函数直接调用 benchmark/code/metrics.py（与主表 full_job 相同）。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/decouple_2612091358/raw'
sys.path.insert(0, HERE); sys.path.insert(0, f'{T}/benchmark/code')
import decouple as DC   # noqa: E402
ALPHAS = (0.5, 1.0, 5.0)
WIN = 10


def native_point_scores(s, n_points):
    p = np.empty(n_points); p[WIN - 1:] = s; p[:WIN - 1] = s[0]
    return p


def task(f):
    from metrics import window_metrics, point_metrics, point_scores, get_metrics
    name = os.path.basename(f)[:-len('_G0.pt')]
    bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
    Z = torch.load(f, weights_only=False)
    rec, wl = Z['rec'], Z['labels'].astype(int)
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    out = []
    a0 = None
    for g in (0, 1, 2):
        v, s, A, L = DC.recombine(rec, g)
        if g == 0:
            a0 = A
            chk = float(np.max(np.abs(s - Z['test']) / (np.abs(Z['test']) + 1e-6)))
        nrm, ano = wl == 0, wl == 1
        lv = L.mean(1)
        pm = {}
        for agg, ps in (('主表', point_scores(s, len(pl))), ('原生', native_point_scores(s, len(pl)))):
            pm[agg] = (ps, get_metrics(ps, pl, slidingWindow=int(sw), pred=None))
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            wm = window_metrics(s, wl, thr)
            r = dict(数据集=ds, 实体=ent, 骨干=bb, 组=f'G{g}', alpha=al, 阈值=thr, 窗口AUROC=wm['AUROC'], 窗口AUPRC=wm['AUPRC'],
                     误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean()),
                     授权变化比例=float((A != a0).mean()), 由拒变豁免=float(((a0 == 0) & (A == 1)).mean()), 由豁免变拒=float(((a0 == 1) & (A == 0)).mean()),
                     水平项均值_正常=float(lv[nrm].mean()), 水平项均值_异常=float(lv[ano].mean()) if ano.any() else np.nan,
                     水平项非零比例_正常=float((lv[nrm] > 0).mean()), 水平项非零比例_异常=float((lv[ano] > 0).mean()) if ano.any() else np.nan,
                     G0分量重组误差=chk)
            for agg, (ps, m) in pm.items():
                r[f'{agg}_点AUROC'] = float(m['AUC-ROC']); r[f'{agg}_点VUS-PR'] = float(m['VUS-PR'])
                from metrics import prf
                r[f'{agg}_点F1@α'] = prf(ps > thr, pl)[2]
            out.append(r)
    return out


def online_check(f0):
    """4 个任务：G1 / G2 在线运行 vs 由 G0 导出离线组合；状态轨迹与骨干误差逐值比较"""
    Z0 = torch.load(f0, weights_only=False); rows = []
    for g in (1, 2):
        fg = f0.replace('_G0.pt', f'_G{g}.pt')
        if not os.path.isfile(fg):
            continue
        Zg = torch.load(fg, weights_only=False)
        v_off, t_off, _, _ = DC.recombine(Z0['rec'], g)
        same_traj = all(all((a[k] is None and b[k] is None) or torch.equal(a[k], b[k]) for k in a) for a, b in zip(Z0['rec']['traj'], Zg['rec']['traj']))
        same_r = all(torch.equal(a['r'], b['r']) and torch.equal(a['dl2'], b['dl2']) and torch.equal(a['a'], b['a'])
                     for ph in ('val', 'test') for a, b in zip(Z0['rec'][ph], Zg['rec'][ph]))
        rows.append(dict(任务=os.path.basename(f0)[:-6], 组=f'G{g}', 批数=len(Zg['rec']['traj']), 状态轨迹逐值相同=same_traj, 骨干误差与dl逐值相同=same_r,
                         测试分数最大相对差=float(np.max(np.abs(t_off - Zg['test']) / (np.abs(Zg['test']) + 1e-6))),
                         验证分数最大相对差=float(np.max(np.abs(v_off - Zg['val']) / (np.abs(Zg['val']) + 1e-6)))))
    return rows


def main():
    fs = sorted(glob.glob(f'{RAW}/*_G0.pt'))
    with Pool(10) as p:
        rows = [r for rs in p.map(task, fs) for r in rs]
    D = pd.DataFrame(rows); D.to_csv(f'{HERE}/逐任务数据.csv', index=False)
    print('tasks', len(fs), 'rows', len(D), '; G0 分量重组最大相对误差', D['G0分量重组误差'].max())
    chk = [r for f in fs for r in online_check(f)]
    print(pd.DataFrame(chk).to_string(index=False))


if __name__ == '__main__':
    main()
