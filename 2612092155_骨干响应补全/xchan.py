"""跨通道响应：对每个输入通道 c，把响应能量 G_cc = mean ‖J_c‖² 拆成"被扰动通道自身输出"与"其他输出通道"两部分（δ = 0.25，
同一批源域校准窗口；并核对对角线与 run_respw.py 保存的 G 一致）。  python xchan.py <ds> <entity> <骨干>
输出 results/A1/B5_10_respw/xchan/<任务>.pt：self (C,)、cross (C,)、G 对角线复核误差。"""
import math, os, sys
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_10_respw')
import respw as P   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_10_respw/xchan'


@torch.no_grad()
def split(rfun, X, delta, C):
    n = max(1, P.MAX_FWD // (2 * C)); eye = torch.eye(C, device=X.device) * delta
    selfE = torch.zeros(C, dtype=torch.float64, device=X.device); allE = torch.zeros_like(selfE)
    for i in range(0, X.shape[0], n):
        xb = X[i:i + n]; b = xb.shape[0]
        xp = (xb[:, None] + eye[None, :, None, :]).reshape(b * C, *xb.shape[1:])
        xm = (xb[:, None] - eye[None, :, None, :]).reshape(b * C, *xb.shape[1:])
        J = ((rfun(xp) - rfun(xm)) / (2 * delta) / math.sqrt(P.T_EFF)).reshape(b, C, P.T_EFF, C).double()   # (b, C_in, T, C_out)
        E = (J ** 2).sum(2)                                                                                # (b, C_in, C_out)
        allE += E.sum((0, 2)); selfE += torch.diagonal(E, dim1=1, dim2=2).sum(0)
    N = X.shape[0]
    return selfE / N, (allE - selfE) / N


if __name__ == '__main__':
    ds, ent, bb = sys.argv[1:4]
    import numpy as np
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    R = P.DC.R
    D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
    f = R.build_backbone(bb, ds, ent, 0, R.PD.NVAR[ds], R.PD.WIN, dev)
    tail = int(getattr(f, 'tail', 0) or 0); C = R.PD.NVAR[ds]
    tr = D['train']; idx = torch.linspace(0, len(tr) - 1, min(len(tr), P.N_CAL)).long()
    s, c = split(P.resid_raw(f, tail), tr[idx].to(dev), P.DELTAS[0], C)
    G = torch.load(f'{P.HERE}/../../../results/A1/B5_10_respw/raw/{ds}_{ent}_{bb}.pt', weights_only=False)['G'][0.25].double()
    err = float((torch.diagonal(G).to(s.device) - (s + c)).abs().max() / (torch.diagonal(G).abs().max() + 1e-12))
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(self=s.cpu(), cross=c.cpu(), diag_err=err), f'{OUT}/{ds}_{ent}_{bb}.pt')
    print(ds, bb, 'diag 复核相对误差', err, flush=True)
