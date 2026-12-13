"""Step 26 第 6 节：实现与数学核验（运行前）。python test_clat.py [ds 实体 骨干]（默认 GECCO GECCO MLP；TimesNet 需经 strict_tn.py）
1 恒等传输 = 原窗口；2 q̄² + r_c² = mean q²；3 传输的水平 / 振幅作用（含 64 点历史片段的显式变换）；
4 单一共享模式且无私有扰动时，变分更新 = 标准线性高斯后验（复合似然权重 γ）；5 协方差正定、后验有限、责任度归一；
6 固定 D 时坐标更新下界不下降；7 窗口评分因果（改动后续窗口不影响已评分窗口与上一批之前的状态）；
8 缺失振幅维的边缘化 = 显式子向量高斯密度；9 骨干冻结（参数不变、不求梯度）。"""
import sys

import numpy as np
import torch
from scipy.stats import multivariate_normal

import clat as CL

ds, ent, bb = (sys.argv[1:4] if len(sys.argv) >= 4 else ('GECCO', 'GECCO', 'MLP'))
torch.manual_seed(0); rng = np.random.RandomState(0)
D, f, S, raw, L = CL.setup(ds, ent, bb, 0); ws0 = CL.wsum(f)
va = S['val']; C = va.win.shape[2]; dev = CL.DEV
res = {}

# 1 恒等传输
x = va.win[:512].to(dev); w = x[:, -CL.WIN:].mean(1)
Tx = w[:, None] - 0.0 + torch.exp(torch.zeros(C, device=dev))[None, None] * (x - w[:, None])
res['1_恒等传输_最大绝对差'] = float((Tx - x).abs().max())
# 2 残差能量
with torch.no_grad():
    q = (x - f(x))[:, -CL.WIN:].double()
qb = q.mean(1); rc = ((q - qb[:, None]) ** 2).mean(1).sqrt()
res['2_残差能量_最大相对差'] = float(((qb ** 2 + rc ** 2) - (q ** 2).mean(1)).abs().max() / (q ** 2).mean(1).abs().max())
# 3 传输作用
d = torch.from_numpy(rng.normal(0, 1, C)).to(dev); s = torch.from_numpy(rng.normal(0, 0.5, C)).to(dev)
Tx = w[:, None] - d.float()[None, None] + torch.exp(-s.float())[None, None] * (x - w[:, None])
res['3a_尾均值=w−d_最大差'] = float((Tx[:, -CL.WIN:].mean(1) - (w - d.float()[None])).abs().max())
res['3b_中心化振幅缩放_最大相对差'] = float(((Tx - Tx[:, -CL.WIN:].mean(1, keepdim=True)) - torch.exp(-s.float())[None, None] * (x - w[:, None])).abs().max() / (x - w[:, None]).abs().max())
# 显式变换 64 点片段：Stream 的 pts / ends 重建
pts = torch.cat([raw['tr_pts'], raw['va_new']]); off = len(raw['tr_pts'])
idx = torch.arange(100, 400); ends = off + CL.WIN - 1 + idx
seg = CL.segments(pts, ends).to(dev).double()                                  # (n, 64, C)
wi = va.win[idx].to(dev)[:, -CL.WIN:].mean(1).double()
segT = wi[:, None] - d[None, None] + torch.exp(-s)[None, None] * (seg - wi[:, None])
ell_explicit = torch.log(CL.detr_std(segT).clamp_min(CL.S_MIN))
y = CL.raw_features(f, va.win[idx], va.sd[idx], d, s)
res['3c_传输后对数振幅_显式vs公式_最大差'] = float((ell_explicit - y[..., 1]).abs().max())
res['3d_特征w=w−d_最大差'] = float((y[..., 0] - (wi - d[None])).abs().max())

# 源域与模型（只为核验，不写缓存）
src = CL.fit_source(f, S, 0)
model = CL.Model(src, 'L1'); m0 = CL.Model(src, 'L0')
y = CL.raw_features(f, va.win[:CL.B], va.sd[:CL.B], torch.zeros(C, dtype=torch.float64, device=dev), torch.zeros(C, dtype=torch.float64, device=dev))
u, miss = src.std(y)
gamma = 1.0 / max(L, 64)

# 4 单一共享模式、无私有扰动 → 线性高斯后验
lp = torch.log(torch.tensor([1.0, 0, 0, 0], dtype=torch.float64, device=dev))
inf = model.infer(u, miss, gamma, logpA=lp)
Sig_inv = torch.where(miss[:, :, None, None], model.lik_prep['noell'][0][0][None], model.lik_prep['full'][0][0][None])
for Dk in (1, 2):
    Bm = model.Bs[Dk][..., 0]; Q = model.Qs[Dk][0, 0]
    lam = 1 / Q + gamma * torch.einsum('ci,ncij,cj->c', Bm, Sig_inv, Bm)
    m_cf = (gamma * torch.einsum('ci,ncij,ncj->c', Bm, Sig_inv, u)) / lam
    res[f'4_线性高斯后验_D{Dk}_m最大相对差'] = float(((inf['m'][Dk][:, 0] - m_cf).abs() / m_cf.abs().clamp_min(1e-12)).max())
    res[f'4_线性高斯后验_D{Dk}_V最大相对差'] = float(((inf['V'][Dk][:, 0, 0] - 1 / lam).abs() * lam).max())
# 5 正定、有限、归一
ev = torch.linalg.eigvalsh(model.Ca).min()
evs = min(float(torch.linalg.eigvalsh(model.Ca + (model.Bs[k] @ model.Qs[k] @ model.Bs[k].transpose(-1, -2))[None]).min()) for k in (1, 2))
inf = model.infer(u, miss, gamma, record_F=True)
res['5_最小特征值_C_A'] = float(ev); res['5_最小特征值_C_A+BQBᵀ'] = evs
res['5_后验V最小特征值'] = min(float(torch.linalg.eigvalsh(inf['V'][k]).min()) for k in (1, 2))
res['5_责任度归一误差'] = float((inf['rA'].sum(0) - 1).abs().max())
res['5_有限'] = bool(all(torch.isfinite(t).all() for t in (inf['F'], inf['pD'], model.score(u, miss))))
# 6 下界单调
res['6_下界最大下降_相对'] = max(float((Ft[:-1] - Ft[1:]).clamp_min(0).max() / Ft.abs().max()) for Ft in inf['Ftr'])
inf0 = m0.infer(u, miss, gamma, record_F=True)
res['6_L0下界最大下降_相对'] = max(float((Ft[:-1] - Ft[1:]).clamp_min(0).max() / Ft.abs().max()) for Ft in inf0['Ftr'])
# 7 因果：改动第 300 个窗口之后的输入，前 300 个窗口的分数与第一批之后的状态不变
st1 = CL.Stream(raw['va_ctx'], raw['tr_pts'], raw['va_new'][:1200], L)
mod = raw['va_new'][:1200].clone(); mod[300 + CL.WIN - 1:] += 5.0
st2 = CL.Stream(raw['va_ctx'], raw['tr_pts'], mod, L)
z = torch.zeros(C, dtype=torch.float64, device=dev)
s1, _, _ = CL.run_stream(f, model, st1, z, z, gamma); s2, _, _ = CL.run_stream(f, model, st2, z, z, gamma)
res['7_因果_前300窗口分数最大差'] = float(np.abs(s1[:300] - s2[:300]).max())
res['7_因果_第300窗口后存在差异(对照)'] = float(np.abs(s1[300:] - s2[300:]).max())
# 8 缺失振幅维的边缘化
Cov = model.Ca[2, 0].cpu().numpy(); uu = rng.normal(size=4)
P, ld, k = CL.gauss_prep(model.Ca[2, 0], CL.PAT['noell'].to(dev))
lp_embed = -0.5 * (k * CL.LOG2PI + float(ld) + float(torch.tensor(uu, device=dev) @ P @ torch.tensor(uu, device=dev)))
o = [0, 2, 3]
res['8_缺失维边缘化_密度差'] = abs(lp_embed - multivariate_normal(np.zeros(3), Cov[np.ix_(o, o)]).logpdf(uu[o]))
res['8_缺失维_未观测分量不影响'] = float(torch.tensor([1., 0, 0, 0], device=dev, dtype=torch.float64) @ P @ torch.tensor([0., 1, 0, 0], device=dev, dtype=torch.float64))
# 9 骨干冻结
res['9_骨干参数不变'] = CL.wsum(f) == ws0
res['9_骨干不求梯度'] = all(not p.requires_grad for p in f.parameters())
for k, v in res.items():
    print(f'{k}: {v}')
