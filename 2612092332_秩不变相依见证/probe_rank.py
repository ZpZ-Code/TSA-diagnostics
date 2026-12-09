"""Step 10 机制探针（CPU、确定性；只用源域正常训练 / 验证数据，不用于训练或调参）。  python probe_rank.py → 机制探针.csv
对每个公开数据集（见证与骨干无关，只用最后 10 点；窗长 10 的数据即可），在训练段 16 个等距的 256 窗连续批上施加整批变换：
  平移：逐通道 + δ_c，δ_c ~ U(−2, 2)（训练标准差单位）；增益：逐通道 × γ_c，γ_c ~ U(0.5, 2)；
  单调非线性：x + 0.3·x³（逐通道严格递增）；
  依赖破坏-置乱：随机一半通道在批内打乱时间顺序（保持各自批内边缘分布）；依赖破坏-错位：随机一半通道批内循环平移 32 个点。
三种见证：D0 = B5_8 原样（训练 CDF + 原 P，τ 取 8192 个等距验证窗口的 99% 分位，同 calibrate）；
D1 = 批内秩 + 原 P；D2 = 批内秩 + 匹配 P；D1 / D2 的 τ 用同一映射在验证流全部窗口上重算。
报告：窗口分数（mean_c D）变换后 / 变换前的中位比、最大绝对变化、授权比例（分数 ≤ τ）变换前后；另核对 D0 的逐点实现与原 cw.residual 一致。"""
import os, sys
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(8)
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_12_rankwit')
import rankwit as W   # noqa: E402
M, R = W.M, W.DC.R
HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'), ('GECCO', 'GECCO'), ('PUMP', 'PUMP')]
B, TL = M.B, W.TAIL


def d0_points(cw, pts):
    g = cw.gauss(pts)[:, cw.keep]
    r = torch.zeros_like(pts); r[:, cw.keep] = ((g @ cw.P) / cw.d) ** 2
    return r


def main():
    rows = []
    for ds, ent in TASKS:
        D = R.PD.load_entity(ds, ent, 10)
        tr, va = D['train'], D['val']
        tr_pts = torch.cat([tr[0, :-1], tr[:, -1]]).float()
        cw = M.DependenceWitness(tr_pts, torch.device('cpu'))
        vv = va[torch.linspace(0, len(va) - 1, min(len(va), 8192)).long()]
        tau0 = float(torch.quantile(cw.residual(vv).mean(1), 0.99))
        w1 = W.RankWitness(cw.P, cw.d, cw.keep); w2 = W.RankWitness(*W.matched_precision(tr_pts))
        tau1 = float(torch.quantile(W.stream_scores(w1, va, 'cpu'), 0.99)); tau2 = float(torch.quantile(W.stream_scores(w2, va, 'cpu'), 0.99))
        fns = {'D0': (lambda p: d0_points(cw, p), tau0), 'D1': (w1.point_residual, tau1), 'D2': (w2.point_residual, tau2)}
        # 核对：D0 逐点实现 = 原 cw.residual
        x0 = tr[1000:1000 + B]
        chk = float((W.window_mean(d0_points(cw, W.batch_points(x0)), B) - cw.residual(x0)).abs().max())
        rows.append(dict(数据集=ds, 变换='核对', 见证='D0', 量='逐点实现与原 cw.residual 最大差', 值=chk))
        for k, (_, t) in fns.items():
            rows.append(dict(数据集=ds, 变换='阈值', 见证=k, 量='τ', 值=t))
        C = tr.shape[2]
        starts = np.linspace(0, len(tr) - B, 16).astype(int)
        g = torch.Generator().manual_seed(0)
        res = {}
        for s in starts:
            pts = W.batch_points(tr[s:s + B]).double()
            N = pts.shape[0]
            half = torch.randperm(C, generator=g)[:C // 2]
            perm = pts.clone(); idx = torch.randperm(N, generator=g); perm[:, half] = pts[idx][:, half]
            lag = pts.clone(); lag[:, half] = torch.roll(pts[:, half], 32, 0)
            T = {'平移': pts + (torch.rand(C, generator=g, dtype=torch.float64) * 4 - 2),
                 '增益': pts * (torch.rand(C, generator=g, dtype=torch.float64) * 1.5 + 0.5),
                 '单调非线性': pts + 0.3 * pts ** 3, '依赖破坏-置乱': perm, '依赖破坏-错位32': lag}
            for k, (fn, tau) in fns.items():
                base = W.window_mean(fn(pts.float()), B).mean(1)
                for tn, pt in T.items():
                    sc = W.window_mean(fn(pt.float()), B).mean(1)
                    res.setdefault((k, tn), []).append((base, sc, tau))
        for (k, tn), L in res.items():
            b = torch.cat([x[0] for x in L]); s = torch.cat([x[1] for x in L]); tau = L[0][2]
            for q, v in {'窗口分数 变换后/变换前 中位比': float((s / b.clamp_min(1e-12)).median()), '窗口分数 最大绝对变化': float((s - b).abs().max()),
                         '窗口分数 变换前中位': float(b.median()), '窗口分数 变换后中位': float(s.median()),
                         '授权比例 变换前': float((b <= tau).float().mean()), '授权比例 变换后': float((s <= tau).float().mean())}.items():
                rows.append(dict(数据集=ds, 变换=tn, 见证=k, 量=q, 值=v))
        print(ds, 'done', flush=True)
    pd.DataFrame(rows).to_csv(f'{HERE}/机制探针.csv', index=False)


if __name__ == '__main__':
    main()
