"""Step 9 理论与实现核验（CPU，确定性）。  python test_inverse.py > 单元测试输出.txt
  1. 往返误差：M⁻¹(M(x))、M(M⁻¹(y))，区间内部与两端外延，随机保序流（θ 取 N(0,1)，含被截断到 ±3 的段）。
  2. 恒等：θ = 0、β = 0 时 M 为恒等；真实骨干（SMD × MLP / PatchTST）上 R_exact = R_local = 原跟随器路径 (X − o − f(X − o))²。
  3. 同段 / 跨段：用"恒等 + 扰动"的合成重构，扰动小于到段边界的距离时两种误差逐值相同，跨段时给出差异。
  4. 梯度：inverse 对 θ、β 的 gradcheck（float64，取离结点足够远的点）；以及 ∂M⁻¹(M(x))/∂θ = 0。"""
import os, sys
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_11_invadapt')
import invadapt as I   # noqa: E402
OPF = I.M.OrderPreservingFlow
torch.manual_seed(0)


def rand_flow(C=6, K=16, dtype=torch.float32, scale=1.0):
    lo, hi = -torch.rand(C) * 3 - 1, torch.rand(C) * 3 + 1
    fl = OPF(lo, hi, K).to(dtype)
    with torch.no_grad():
        fl.theta.copy_(torch.randn(K, C, dtype=dtype) * scale); fl.beta.copy_(torch.randn(C, dtype=dtype) * 0.5)
    return fl


print('== 1. 往返误差（float32 / float64）')
for dt in (torch.float32, torch.float64):
    fl = rand_flow(dtype=dt, scale=1.5)
    span = fl.w * fl.K
    x_in = fl.lo + torch.rand(20000, 6, dtype=dt) * span                         # 区间内部
    x_out = torch.cat([fl.lo - torch.rand(5000, 6, dtype=dt) * 10 * span, fl.lo + span + torch.rand(5000, 6, dtype=dt) * 10 * span])  # 两端外延
    with torch.no_grad():
        for nm, x in (('内部', x_in), ('外延', x_out)):
            y = fl(x)[0]; xr = I.flow_inverse(fl, y)[0]; yr = fl(xr)[0]
            print(f'{str(dt):14s} {nm}: max|M⁻¹(M(x)) − x| / (|x|+1) = {float(((xr - x).abs() / (x.abs() + 1)).max()):.3g}，'
                  f'max|M(M⁻¹(y)) − y| / (|y|+1) = {float(((yr - y).abs() / (y.abs() + 1)).max()):.3g}，'
                  f'段号一致比例 = {float((I.flow_forward(fl, x)[2] == I.flow_inverse(fl, y)[1]).float().mean()):.6f}')

print('\n== 2. 恒等保序流')
fl = rand_flow(scale=0.0)
with torch.no_grad():
    fl.beta.zero_()
    x = torch.randn(10000, 6) * 5
    print('max|M(x) − x| =', float((fl(x)[0] - x).abs().max()), '  max|M⁻¹(x) − x| =', float((I.flow_inverse(fl, x)[0] - x).abs().max()))
DC = I.DC; R = DC.R
for bb in ('MLP', 'PATCHTST'):
    D = R.PD.load_entity('SMD', 'machine-1-1', R.INPUT_WIN[bb])
    f = R.build_backbone(bb, 'SMD', 'machine-1-1', 0, R.PD.NVAR['SMD'], R.PD.WIN, torch.device('cpu'))
    tail = int(getattr(f, 'tail', 0) or 0)
    tr = D['train']; pts = torch.cat([tr[0, :-1], tr[:, -1]])
    fl = OPF(torch.quantile(pts[::10], 0.001, 0), torch.quantile(pts[::10], 0.999, 0), 16)
    off = torch.zeros(R.PD.NVAR['SMD']); off[:5] = torch.tensor([0.7, -1.3, 2.0, 0.0, -0.4])
    x = D['test'][:512]
    Rl, Rx, cr, srel = I.both_errors(f, tail, fl, off, x)
    with torch.no_grad():
        z = x - off; e = (z - f(z)) ** 2; e = (e[:, -tail:] if tail else e).mean(1)
    print(f'SMD × {bb}（恒等流、非零 offset）：max|R_exact − R_local| / R = {float(((Rx - Rl).abs() / (Rl + 1e-12)).max()):.3g}，'
          f'max|R_local − 原跟随器路径| / R = {float(((Rl - e).abs() / (e + 1e-12)).max()):.3g}，跨段比例 = {float(cr.mean()):.4f}')

print('\n== 3. 同段 / 跨段（合成重构 f(Y) = Y + η；float64 验证数学等价，float32 量化数值误差）')
for dt in (torch.float64, torch.float32):
    fl = rand_flow(scale=1.5, dtype=dt)
    with torch.no_grad():
        x = fl.lo + torch.rand(20000, 6, dtype=dt) * fl.w * fl.K
        y, sl, k = I.flow_forward(fl, x)
        for eta_scale in (0.01, 0.3, 1.0, 3.0):
            fy = y + torch.randn_like(y) * eta_scale * (fl.w * sl)
            xr, k2 = I.flow_inverse(fl, fy)
            e_loc = ((fy - y) / sl) ** 2; e_ex = (x - xr) ** 2
            same = k == k2
            rs = (e_ex - e_loc).abs() / (e_loc + 1e-30)
            absd = ((x - xr).abs() - ((fy - y) / sl).abs()).abs()[same]                # 同段处 |残差| 的绝对差
            q = lambda v, p: float(v.quantile(p)) if v.numel() else float('nan')
            ratio = e_ex[~same] / (e_loc[~same] + 1e-30)
            print(f'{str(dt):14s} 扰动 {eta_scale:4.2f} 段宽：跨段比例 {float((~same).float().mean()):.3f}；同段处 e 最大相对差 {float(rs[same].max()):.2e}'
                  f'（中位 {q(rs[same], 0.5):.1e}），同段处 |残差| 最大绝对差 {float(absd.max()):.2e}（|x| 最大 {float(x.abs().max()):.1f}）；'
                  f'跨段处 e_exact/e_local 中位 {q(ratio, 0.5):.3f}，5%–95% [{q(ratio, 0.05):.3f}, {q(ratio, 0.95):.3f}]')

print('\n== 4. 梯度')
fl = rand_flow(C=3, K=8, dtype=torch.float64, scale=0.8)
with torch.no_grad():
    s, ell = I._knots(fl)
    yk = ell + fl.beta                                                            # y 空间的结点
    kk = torch.randint(0, 8, (40, 3)); frac = 0.2 + 0.6 * torch.rand(40, 3, dtype=torch.float64)
    ynext = torch.cat([yk[1:], (yk[-1] + s[-1] * fl.w)[None]])
    y0 = yk.gather(0, kk) + frac * (ynext.gather(0, kk) - yk.gather(0, kk))          # 每段内部、离结点 ≥ 20% 段长
theta0, beta0 = fl.theta.detach().clone(), fl.beta.detach().clone()


def inv_of(theta, beta):
    fl.theta.data, fl.beta.data = theta, beta
    th = torch.nn.Parameter(theta); be = torch.nn.Parameter(beta)
    old_t, old_b = fl.theta, fl.beta
    fl.theta, fl.beta = th, be
    out = I.flow_inverse(fl, y0)[0]
    fl.theta, fl.beta = old_t, old_b
    return out


def g_fn(theta, beta):
    fl2 = rand_flow(C=3, K=8, dtype=torch.float64)
    fl2.lo, fl2.w = fl.lo, fl.w
    del fl2.theta, fl2.beta
    fl2.theta, fl2.beta = theta, beta
    return I.flow_inverse(fl2, y0)[0]


ok = torch.autograd.gradcheck(g_fn, (theta0.clone().requires_grad_(True), beta0.clone().requires_grad_(True)), eps=1e-6, atol=1e-6, rtol=1e-4)
print('gradcheck（inverse 对 θ、β，float64）：', ok)
th = theta0.clone().requires_grad_(True); be = beta0.clone().requires_grad_(True)
fl3 = rand_flow(C=3, K=8, dtype=torch.float64); fl3.lo, fl3.w = fl.lo, fl.w
del fl3.theta, fl3.beta
fl3.theta, fl3.beta = th, be
x0 = I.flow_inverse(fl3, y0)[0].detach()
rt = I.flow_inverse(fl3, fl3(x0)[0])[0]
rt.sum().backward()
print('∂ Σ M⁻¹(M(x)) / ∂θ 最大绝对值 =', float(th.grad.abs().max()), '，/∂β =', float(be.grad.abs().max()))
