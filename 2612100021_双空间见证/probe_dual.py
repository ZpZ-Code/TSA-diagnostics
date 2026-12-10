"""Step 11 等价性测试与源域机制探针（CPU、确定性；只用源域正常训练 / 验证数据）。  python probe_dual.py → 等价与探针.csv
等价性：
  1. 逐点：D_rank + D_ref + D_cross 与 D_original（原 DependenceWitness 公式）的最大相对差，float32 与 float64；
  2. 窗口：S1 窗口分数与原 cw.residual 的最大绝对差；在原阈值 τ0 下的授权翻转数（验证流全部窗口 + 训练段 16 个批）。
机制探针（同 Step 10 的五种整批变换，训练段 16 个等距 256 窗批）：
  各分量（rank / ref / cross / orig / sep）窗口分数变换后 / 前的中位比；S0/S1（τ0）与 S2（τ_sep）授权比例变换前后；
  正常批（未变换）上交叉项为负 / 为正的逐点比例、"抵消"比例（D_original < max(D_rank, D_ref)）。"""
import copy, os, sys
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(8)
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_13_dualwit')
import dualwit as W   # noqa: E402
M, R = W.M, W.DC.R
HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'), ('GECCO', 'GECCO'), ('PUMP', 'PUMP')]
B = M.B


def to64(cw):
    c = copy.copy(cw)
    c.ref, c.P, c.d = cw.ref.double(), cw.P.double(), cw.d.double()
    return c


def main():
    rows = []
    add = lambda ds, tr, k, q, v: rows.append(dict(数据集=ds, 变换=tr, 见证=k, 量=q, 值=float(v)))
    for ds, ent in TASKS:
        D = R.PD.load_entity(ds, ent, 10)
        tr, va = D['train'], D['val']
        tr_pts = torch.cat([tr[0, :-1], tr[:, -1]]).float()
        cw = M.DependenceWitness(tr_pts, torch.device('cpu'))
        vv = va[torch.linspace(0, len(va) - 1, min(len(va), 8192)).long()]
        tau0 = float(torch.quantile(cw.residual(vv).mean(1), 0.99))
        w1, w2 = W.AnchoredWitness(cw, 'S1'), W.AnchoredWitness(cw, 'S2')
        tau2 = float(torch.quantile(W.stream_scores(w2, va, 'cpu'), 0.99))
        add(ds, '阈值', 'S0/S1', 'τ0', tau0); add(ds, '阈值', 'S2', 'τ_sep', tau2)
        # ---- 等价性 ----
        starts = np.linspace(0, len(tr) - B, 16).astype(int)
        e32 = e64 = 0.0; wdiff = 0.0; flips = 0; nwin = 0
        w64 = W.AnchoredWitness(to64(cw), 'S1')
        for X in [tr[s:s + B] for s in starts] + [va[i:i + B] for i in range(0, len(va), B)]:
            pts = W.batch_points(X)
            c = w1.components(pts); e32 = max(e32, float((c['rank'] + c['ref'] + c['cross'] - c['orig']).abs().max() / (c['orig'].abs().max() + 1e-12)))
            c64 = w64.components(pts.double()); e64 = max(e64, float((c64['rank'] + c64['ref'] + c64['cross'] - c64['orig']).abs().max() / (c64['orig'].abs().max() + 1e-12)))
            s1 = w1.residual(X).mean(1); s0 = cw.residual(X).mean(1)
            wdiff = max(wdiff, float((s1 - s0).abs().max())); flips += int(((s1 <= tau0) != (s0 <= tau0)).sum()); nwin += len(s0)
        add(ds, '等价', 'S1', '逐点分解最大相对差 float32', e32); add(ds, '等价', 'S1', '逐点分解最大相对差 float64', e64)
        add(ds, '等价', 'S1', '窗口分数与原 cw.residual 最大绝对差', wdiff); add(ds, '等价', 'S1', '原阈值下授权翻转数', flips); add(ds, '等价', 'S1', '核对窗口数', nwin)
        # ---- 机制探针 ----
        C = tr.shape[2]; g = torch.Generator().manual_seed(0)
        res = {}; signs = []
        for s in starts:
            pts = W.batch_points(tr[s:s + B]).double()
            N = pts.shape[0]; half = torch.randperm(C, generator=g)[:C // 2]
            perm = pts.clone(); idx = torch.randperm(N, generator=g); perm[:, half] = pts[idx][:, half]
            lag = pts.clone(); lag[:, half] = torch.roll(pts[:, half], 32, 0)
            Tf = {'无变换': pts, '平移': pts + (torch.rand(C, generator=g, dtype=torch.float64) * 4 - 2), '增益': pts * (torch.rand(C, generator=g, dtype=torch.float64) * 1.5 + 0.5),
                  '单调非线性': pts + 0.3 * pts ** 3, '依赖破坏-置乱': perm, '依赖破坏-错位32': lag}
            base = None
            for tn, pt in Tf.items():
                c = w1.components(pt.float())
                sc = {k: W.window_mean(c[k], B).mean(1) for k in ('rank', 'ref', 'cross', 'orig')}
                sc['sep'] = sc['rank'] + sc['ref']
                if tn == '无变换':
                    base = sc; k = cw.keep
                    signs.append(((c['cross'][:, k] < 0).float().mean(), (c['cross'][:, k] > 0).float().mean(),
                                  (c['orig'][:, k] < torch.maximum(c['rank'][:, k], c['ref'][:, k])).float().mean()))
                res.setdefault(tn, []).append((base, sc))
        for tn, L in res.items():
            for k in ('rank', 'ref', 'cross', 'orig', 'sep'):
                b = torch.cat([x[0][k] for x in L]); s_ = torch.cat([x[1][k] for x in L])
                add(ds, tn, k, '窗口分数中位', s_.median())
                if tn != '无变换' and k != 'cross':
                    add(ds, tn, k, '变换后/变换前 中位比', (s_ / b.clamp_min(1e-12)).median())
            for k, tau in (('orig', tau0), ('sep', tau2)):
                s_ = torch.cat([x[1][k] for x in L])
                add(ds, tn, {'orig': 'S0/S1', 'sep': 'S2'}[k], '授权比例', (s_ <= tau).float().mean())
        sg = torch.tensor([[float(a) for a in x] for x in signs]).mean(0)
        add(ds, '无变换', 'cross', '交叉项为负的逐点比例', sg[0]); add(ds, '无变换', 'cross', '交叉项为正的逐点比例', sg[1])
        add(ds, '无变换', 'cross', '抵消比例 D_orig<max(D_rank,D_ref)', sg[2])
        print(ds, 'done', flush=True)
    pd.DataFrame(rows).to_csv(f'{HERE}/等价与探针.csv', index=False)


if __name__ == '__main__':
    main()
