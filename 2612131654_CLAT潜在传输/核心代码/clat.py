"""B7_0_clat（Step 26 机制筛查原型，未冻结）：骨干响应感知的交叉条件潜在传输适配（CLAT）。
独立新架构：不继承 B5_20 的 Follower、动态振幅区间、交叉硬门、Copula 授权、保序 Flow、K1b、E、R+E、Step 25 投影。
只复用基础设施：B5_20 的数据加载与标准化（core.data）、冻结骨干（core.backbones）、窗口 / 片段工具（core.ops），严格 TimesNet 由
benchmark/code/strict_tn.py 包装。

记号（逐通道 c；窗口 i；有效尾 = 最后 WIN = 10 点，MLP/TimesNet 即整窗）：
  传输 T_φ(X_i) = w_i − d + e^{−s}(X_i − w_i)，φ = (d, s) 每通道两个共享状态，初值 0
  观测 y = [w, ℓ, q̄, r_c]：w = T 后有效尾均值 = w_i − d；ℓ = T 作用后的 64 点片段（以窗口末点结尾）去趋势标准差的对数
        = log max(S_MIN, e^{−s}·sd_i)（片段经同一仿射变换，去趋势残差按 e^{−s} 缩放）；q = T(X) − f(T(X)) 的有效尾；
        q̄ = mean q，r_c = RMS(q − q̄)，q̄² + r_c² = mean q²
  u = (y − μ)/σ；源域 μ、σ（下限 1e−3）、Σ = 0.99 Σ̂ + 0.01 I 在训练段恒等传输下逐通道估计
  响应 B_L、B_A：训练段等距 ≤ 512 个窗口，δ ∈ {−1, +1} 逐通道独立固定随机符号，配对最小二乘 B = Σ Δu δ / Σ δ²
  共享漂移 D：L1 ∈ {0, L, A}，p(D) = (0.5, 0.25, 0.25)，δ | D ~ N(0, Q = 25)；L0 ∈ {0, LA}，p = (0.5, 0.5)，Q = 25 I₂，B = [B_L, B_A]
  私有扰动 A ∈ {0, LA, R, LAR}，p(A) = (0.95, 0.02, 0.02, 0.01)，Ω = 25·diag(掩码)
  u | D, A ~ N(B_D δ, Σ + Ω_A)
  评分（批更新之前）：S_ic = −log P(A = 0 | u_ic)，δ 解析边缘化，3×4（L0 为 2×4）组合；S_i = mean_c S_ic
  批推断：每个 D 做 5 次坐标更新的条件变分（q(δ) = N(m, V)，私有模式责任度），复合似然权重 γ = 1/max(L, 64)；
        p_D = softmax(log p(D) + F_D)；d += σ_w p_L m_L，s += σ_ℓ p_A m_A（s 截断 [−5, 5]）；只影响下一批
  缺失振幅（没有完整 64 点真实历史）：从高斯密度与响应向量中边缘化 ℓ 维（嵌入式精度矩阵，ℓ 维精度为 0）

  python clat.py <ds> <实体> <骨干> --branch L0|L1 [--seed 0]     公开集在线运行（验证流先评分后推断，测试继承验证结束状态）
  python clat.py <ds> <实体> <骨干> --controlled [--seed 0]       受控机制验证（源域留出验证段上注入已知干预，不用测试标签）
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

T = '/data/datasets/zpz/warehouse/TSA'; V20 = f'{T}/baselines/A1/B5_20_k1b'
sys.path.insert(0, V20)
from core import data as PD                                    # noqa: E402  数据与标准化（基础设施）
from core.backbones import build_backbone, INPUT_WIN           # noqa: E402  冻结骨干
from core.ops import stream_points, segments                   # noqa: E402
from core.config import SEG, S_MIN                             # noqa: E402  片段长 64、对数振幅下限（与已有口径相同）

OUT = f'{T}/results/A1/B7_0_clat'
WIN = PD.WIN                         # 10：有效尾长
B = 256                              # 批大小（协议）
# ---- 本轮预先固定的原型常数（方案第 1–5 节；不搜索）----
SIG_FLOOR = 1e-3; SHRINK = 0.99
N_RESP = 512; RESP_DELTA = 1.0; VAL_DELTAS = (-2.0, -0.5, 0.5, 2.0)
Q_SCALE = 25.0; OMEGA = 25.0
P_D = {'L1': (0.5, 0.25, 0.25), 'L0': (0.5, 0.5)}
P_A = (0.95, 0.02, 0.02, 0.01)
A_MASK = torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.float64)   # 0 / LA / R / LAR
VI_ITERS = 5; S_CLIP = 5.0
# ---- 工程常数（计算量，不影响模型定义）----
N_SRC = 20000                        # 源域统计量：训练段等距抽取的窗口数上限
CHUNK = 256
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG2PI = math.log(2 * math.pi)


# ============================== 流与特征 ==============================
def detr_std(X):
    """(n, SEG, C) → (n, C)：逐通道去最小二乘直线后的标准差（与已有 log_amplitude 相同，未取对数、未截断）"""
    t = torch.linspace(-1, 1, X.shape[1], device=X.device, dtype=X.dtype)[None, :, None]
    mu = X.mean(1, keepdim=True); slope = ((X - mu) * t).sum(1, keepdim=True) / (t ** 2).sum()
    return (X - mu - slope * t).std(1)


class Stream:
    """一段流：ctx（骨干输入的前置上下文，只给 L > WIN 的骨干）、prefix（真实连续历史，只用于 64 点片段）、new（本段的新点）。
    窗口 i 的有效尾以 new[WIN − 1 + i] 结尾；片段只用该点及之前真实到达的点。"""

    def __init__(self, ctx, prefix, new, L):
        self.L = L
        self.win = torch.cat([ctx, new]).unfold(0, L, 1).permute(0, 2, 1)            # (N, L, C)
        pts = torch.cat([prefix, new]); off = len(prefix)
        n = len(new) - WIN + 1
        assert self.win.shape[0] == n
        ends = off + WIN - 1 + torch.arange(n)
        ok = ends >= SEG - 1
        self.sd = torch.full((n, new.shape[1]), float('nan'))
        e = ends[ok]
        if len(e):
            self.sd[ok] = torch.cat([detr_std(segments(pts, e[i:i + 4096]).to(DEV)).cpu() for i in range(0, len(e), 4096)])
        self.n = n


def split_streams(D, L, contiguous):
    """B5_20 的窗口张量 → 三段 Stream（与已有协议相同的输入上下文与历史连续性）"""
    c = L - WIN
    tr_all, va_all, te_all = stream_points(D['train']), stream_points(D['val']), stream_points(D['test'])
    empty = tr_all[:0]
    S = dict(train=Stream(tr_all[:c], tr_all[:c], tr_all[c:], L),                      # 训练段前 c 点是训练段自身的真实点
             val=Stream(va_all[:c], tr_all, va_all[c:], L),                              # 验证段紧接训练段
             test=Stream(te_all[:c], torch.cat([tr_all, va_all[c:]]) if contiguous else empty, te_all[c:], L))   # 不连续时不拼接历史
    return S, dict(tr_pts=tr_all, va_ctx=va_all[:c], va_new=va_all[c:])


@torch.no_grad()
def raw_features(f, x, sd, d, s):
    """x (n, L, C) 原窗口，sd (n, C)（nan = 缺历史），d、s (C,) → (n, C, 4) [w, ℓ, q̄, r_c]（float64），以及 T(X)"""
    out = []
    for i in range(0, len(x), CHUNK):
        xi = x[i:i + CHUNK].to(DEV); w = xi[:, -WIN:].mean(1)
        Tx = w[:, None] - d.float()[None, None] + torch.exp(-s.float())[None, None] * (xi - w[:, None])
        q = (Tx - f(Tx))[:, -WIN:].double()
        qb = q.mean(1); rc = ((q - qb[:, None]) ** 2).mean(1).sqrt()
        ell = torch.log(torch.clamp(torch.exp(-s.double())[None] * sd[i:i + CHUNK].to(DEV).double(), min=S_MIN))
        out.append(torch.stack([(w.double() - d.double()[None]), ell, qb, rc], -1))
    return torch.cat(out)


# ============================== 源域模型 ==============================
def gauss_prep(Cov, obs):
    """Cov (..., 4, 4)，obs (4,) bool → 嵌入式精度 (..., 4, 4)（未观测维为 0）、对数行列式、观测维数"""
    o = torch.nonzero(obs).squeeze(1)
    sub = Cov[..., o, :][..., o]
    P = torch.zeros_like(Cov); Pi = torch.linalg.inv(sub)
    idx = o[:, None], o[None, :]
    P[(...,) + idx] = Pi
    return P, torch.linalg.slogdet(sub)[1], len(o)


PAT = {'full': torch.tensor([1, 1, 1, 1], dtype=torch.bool), 'noell': torch.tensor([1, 0, 1, 1], dtype=torch.bool),
       'noR': torch.tensor([1, 1, 0, 0], dtype=torch.bool), 'noR_noell': torch.tensor([1, 0, 0, 0], dtype=torch.bool)}


class Source:
    def __init__(self, mu, sig, Sigma, BL, BA, diag):
        self.mu, self.sig, self.Sigma, self.BL, self.BA, self.diag = mu, sig, Sigma, BL, BA, diag

    def std(self, y):
        u = (y - self.mu[None]) / self.sig[None]
        miss = torch.isnan(u[..., 1]); u = u.clone(); u[..., 1] = torch.where(miss, torch.zeros_like(u[..., 1]), u[..., 1])
        return u, miss

    def save(self, p):
        torch.save(dict(mu=self.mu.cpu(), sig=self.sig.cpu(), Sigma=self.Sigma.cpu(), BL=self.BL.cpu(), BA=self.BA.cpu(), diag=self.diag), p)

    @staticmethod
    def load(p):
        z = torch.load(p, weights_only=False)
        return Source(z['mu'].to(DEV), z['sig'].to(DEV), z['Sigma'].to(DEV), z['BL'].to(DEV), z['BA'].to(DEV), z['diag'])


def fit_source(f, S, seed):
    t0 = time.time(); tr = S['train']; C = tr.win.shape[2]
    zero = torch.zeros(C, device=DEV, dtype=torch.float64)
    idx = torch.linspace(0, tr.n - 1, min(tr.n, N_SRC)).long()
    Y = raw_features(f, tr.win[idx], tr.sd[idx], zero, zero)
    mu = torch.nanmean(Y, 0)
    sig = torch.sqrt(torch.nanmean((Y - mu[None]) ** 2, 0)).clamp_min(SIG_FLOOR)
    U = (Y - mu[None]) / sig[None]
    comp = ~torch.isnan(U[..., 1]).any(1)                                   # 有完整历史的窗口（全部通道同时）
    Uc = U[comp]; Uc = Uc - Uc.mean(0, keepdim=True)
    Sh = torch.einsum('nci,ncj->cij', Uc, Uc) / max(len(Uc) - 1, 1)
    Sigma = SHRINK * Sh + (1 - SHRINK) * torch.eye(4, dtype=torch.float64, device=DEV)[None]
    src = Source(mu, sig, Sigma, None, None, {})
    # ---- 源域传输干预与骨干响应 ----
    okr = torch.nonzero(~torch.isnan(tr.sd[:, 0])).squeeze(1)
    jr = okr[torch.linspace(0, len(okr) - 1, min(len(okr), N_RESP)).long()]
    X, sd = tr.win[jr], tr.sd[jr]
    rng = np.random.RandomState(1000 + seed)
    sgL = torch.from_numpy(rng.choice([-1.0, 1.0], size=(len(jr), C))) * RESP_DELTA
    sgA = torch.from_numpy(rng.choice([-1.0, 1.0], size=(len(jr), C))) * RESP_DELTA
    sw, sl = sig[:, 0].cpu(), sig[:, 1].cpu()
    u0 = src.std(raw_features(f, X, sd, zero, zero))[0]
    XL = X + (sw[None, None] * sgL[:, None]).float()
    uL = src.std(raw_features(f, XL, sd, zero, zero))[0]
    w = X[:, -WIN:].mean(1, keepdim=True); fa = torch.exp(sl[None] * sgA)
    XA = w + fa[:, None].float() * (X - w); sdA = sd * fa.float()
    uA = src.std(raw_features(f, XA, sdA, zero, zero))[0]
    dg = {}
    BLB = []
    for nm, du, sg in (('L', uL - u0, sgL.to(DEV)), ('A', uA - u0, sgA.to(DEV))):
        Bk = (du * sg[..., None]).sum(0) / (sg ** 2).sum(0)[:, None]        # (C, 4)
        res = du - sg[..., None] * Bk[None]
        dg[f'resp_{nm}_B'] = Bk.cpu().numpy().tolist()
        dg[f'resp_{nm}_R2'] = (1 - (res ** 2).sum(0) / (du ** 2).sum(0).clamp_min(1e-300)).cpu().numpy().tolist()      # (C, 4)
        # 跨通道影响：Δu_c 对全部通道 δ 的最小二乘，自身系数能量 vs 其他通道系数能量
        G = sg.cpu().double(); coef = torch.linalg.lstsq(G, du.cpu().reshape(len(G), -1)).solution.reshape(C, C, 4)   # (源通道, 目标通道, 特征)
        own = torch.stack([coef[c, c] for c in range(C)]) ** 2; oth = (coef ** 2).sum(0) - own
        dg[f'resp_{nm}_cross_ratio'] = (oth / own.clamp_min(1e-300)).numpy().tolist()                                    # (C, 4)
        BLB.append(Bk)
    src.BL, src.BA = BLB
    src.diag = dict(dg, n_src=int(len(idx)), n_src_complete=int(comp.sum()), n_resp=int(len(jr)), sec_source=round(time.time() - t0, 2))
    return src


def val_response_check(f, src, va, seed):
    """验证段 δ ∈ {−2, −0.5, 0.5, 2}（全部通道同一 δ）：实际 Δu 与 B δ 的偏差（只作机制诊断）"""
    C = va.win.shape[2]; zero = torch.zeros(C, device=DEV, dtype=torch.float64)
    ok = torch.nonzero(~torch.isnan(va.sd[:, 0])).squeeze(1)
    j = ok[torch.linspace(0, len(ok) - 1, min(len(ok), N_RESP)).long()]
    X, sd = va.win[j], va.sd[j]; u0 = src.std(raw_features(f, X, sd, zero, zero))[0]
    sw, sl = src.sig[:, 0].cpu(), src.sig[:, 1].cpu(); out = {}
    for dl in VAL_DELTAS:
        XL = X + (sw * dl)[None, None].float(); duL = src.std(raw_features(f, XL, sd, zero, zero))[0] - u0
        w = X[:, -WIN:].mean(1, keepdim=True); fa = torch.exp(sl * dl)
        XA = w + fa[None, None].float() * (X - w); duA = src.std(raw_features(f, XA, sd * fa[None].float(), zero, zero))[0] - u0
        for nm, du, Bk in (('L', duL, src.BL), ('A', duA, src.BA)):
            pred = dl * Bk[None]
            out[f'{nm}{dl:+g}'] = dict(mean_du=du.mean((0, 1)).cpu().numpy().tolist(), mean_pred=pred.mean((0, 1)).cpu().numpy().tolist(),
                                       abs_err_per_delta=((du - pred).abs().mean((0, 1)) / abs(dl)).cpu().numpy().tolist(),
                                       rel_err=((du - pred).norm(dim=0).norm(dim=0) / du.norm(dim=0).norm(dim=0).clamp_min(1e-300)).cpu().numpy().tolist())
    return out


# ============================== 潜变量模型 ==============================
class Model:
    """逐通道特征空间工作模型。branch L1：D ∈ {0, L, A}；L0：D ∈ {0, LA}"""

    def __init__(self, src, branch, BL=None, BA=None):
        self.src, self.branch = src, branch
        BL = src.BL if BL is None else BL; BA = src.BA if BA is None else BA
        C = src.Sigma.shape[0]; I = torch.eye(4, dtype=torch.float64, device=DEV)
        self.Ca = src.Sigma[None] + OMEGA * torch.diag_embed(A_MASK.to(DEV))[:, None]                  # (4a, C, 4, 4)
        self.logpA = torch.log(torch.tensor(P_A, dtype=torch.float64, device=DEV))
        self.logpD = torch.log(torch.tensor(P_D[branch], dtype=torch.float64, device=DEV))
        if branch == 'L1':
            self.Bs = [None, BL[..., None], BA[..., None]]                                             # 每个 D≠0：(C, 4, 1)
            q1 = torch.eye(1, dtype=torch.float64, device=DEV) * Q_SCALE
            self.Qs = [None, q1, q1]
        else:
            self.Bs = [None, torch.stack([BL, BA], -1)]                                                 # (C, 4, 2)
            self.Qs = [None, torch.eye(2, dtype=torch.float64, device=DEV) * Q_SCALE]
        self.nD = len(self.Bs)
        # 评分用：δ 边缘化后的协方差 C_A + B Q Bᵀ，按观测模式预计算
        self.score_prep = {}
        for pat, obs in PAT.items():
            Ps, lds = [], []
            for Dk in range(self.nD):
                Cov = self.Ca if Dk == 0 else self.Ca + (self.Bs[Dk] @ self.Qs[Dk] @ self.Bs[Dk].transpose(-1, -2))[None]
                P, ld, k = gauss_prep(Cov, obs.to(DEV)); Ps.append(P); lds.append(ld)
            self.score_prep[pat] = (torch.stack(Ps), torch.stack(lds), k)                              # (nD, 4a, C, 4, 4)，(nD, 4a, C)
        self.lik_prep = {pat: gauss_prep(self.Ca, obs.to(DEV)) for pat, obs in PAT.items()}               # (4a, C, 4, 4)

    # ---- 评分（批更新之前）----
    def logjoint(self, u, miss, resid=True):
        """→ (nD, 4a, n, C) log p(D) p(A) p(u | D, A)（δ 解析边缘化）；resid=False 时边缘化两个骨干残差维（诊断）"""
        pf, pm = ('full', 'noell') if resid else ('noR', 'noR_noell')

        def lj(pat):
            P, ld, k = self.score_prep[pat]
            quad = torch.einsum('nci,dacij,ncj->danc', u, P, u)
            return self.logpD[:, None, None, None] + self.logpA[None, :, None, None] - 0.5 * (k * LOG2PI + ld[:, :, None] + quad)
        return torch.where(miss[None, None], lj(pm), lj(pf))

    def score(self, u, miss, resid=True):
        lj = self.logjoint(u, miss, resid)
        tot = torch.logsumexp(lj.reshape(-1, *lj.shape[2:]), 0)
        a0 = torch.logsumexp(lj[:, 0], 0)
        return tot - a0                                                                                  # (n, C) = −log P(A=0 | u)

    # ---- 批推断 ----
    def _lik_mats(self, miss):
        Pf, ldf, kf = self.lik_prep['full']; Pm, ldm, km = self.lik_prep['noell']
        P = torch.where(miss[None, :, :, None, None], Pm[:, None], Pf[:, None])                       # (4a, n, C, 4, 4)
        ld = torch.where(miss[None], ldm[:, None], ldf[:, None])                                         # (4a, n, C)
        k = torch.where(miss, torch.full_like(miss, km, dtype=torch.float64), torch.full_like(miss, kf, dtype=torch.float64))
        return P, ld, k

    def _resp(self, u, P, ld, Bm, m, Vm, logpA):
        res = u - torch.einsum('cik,ck->ci', Bm, m)[None]
        quad = torch.einsum('nci,ancij,ncj->anc', res, P, res)
        BVB = torch.einsum('cik,ckl,cjl->cij', Bm, Vm, Bm)
        tr = torch.einsum('ancij,cij->anc', P, BVB)
        e = -0.5 * (ld + quad + tr)
        logit = logpA[:, None, None] + e
        logr = logit - torch.logsumexp(logit, 0, keepdim=True)
        return logr.exp(), logr, e

    def _elbo(self, r, logr, e, k, m, Vm, Q, gamma, logpA):
        kd = Q.shape[0]; Qi = torch.linalg.inv(Q)
        kl = 0.5 * (torch.einsum('kl,clk->c', Qi, Vm) + torch.einsum('ck,kl,cl->c', m, Qi, m) - kd + torch.logdet(Q) - torch.logdet(Vm))
        rlogp = torch.where(r > 0, r * logpA[:, None, None], torch.zeros_like(r))
        rlogr = torch.where(r > 0, r * logr, torch.zeros_like(r))
        term = (rlogp - rlogr + r * e).sum(0) - 0.5 * k * LOG2PI                                     # (n, C)
        return -kl + gamma * term.sum(0)

    def infer(self, u, miss, gamma, logpA=None, record_F=False):
        """→ dict(p_D (C, nD), m / V per D, r（最终责任度，按 p_D 加权的 P(A≠0)），F 轨迹)"""
        logpA = self.logpA if logpA is None else logpA
        P, ld, k = self._lik_mats(miss)
        C = u.shape[1]; F, ms, Vs, rs, Ftr = [], [None], [None], [], []
        # D = 0：δ ≡ 0，精确
        e0 = -0.5 * (ld + torch.einsum('nci,ancij,ncj->anc', u, P, u))
        lw0 = logpA[:, None, None] + e0
        F.append(gamma * (torch.logsumexp(lw0, 0) - 0.5 * k * LOG2PI).sum(0))
        rs.append(torch.softmax(lw0, 0))
        for Dk in range(1, self.nD):
            Bm, Q = self.Bs[Dk], self.Qs[Dk]; kd = Q.shape[0]
            m = torch.zeros(C, kd, dtype=torch.float64, device=DEV); Vm = Q[None].expand(C, kd, kd).clone()
            Qi = torch.linalg.inv(Q); tr_ = []          # tr_：下界在每个半步之后的值（固定 D）
            for _ in range(VI_ITERS):
                r, logr, e = self._resp(u, P, ld, Bm, m, Vm, logpA)
                if record_F:
                    tr_.append(self._elbo(r, logr, e, k, m, Vm, Q, gamma, logpA))
                W = torch.einsum('anc,ancij->ncij', r, P)
                Lam = Qi[None] + gamma * torch.einsum('cik,ncij,cjl->ckl', Bm, W, Bm)
                Vm = torch.linalg.inv(Lam); Vm = 0.5 * (Vm + Vm.transpose(-1, -2))
                m = torch.einsum('ckl,cl->ck', Vm, gamma * torch.einsum('cik,ncij,ncj->ck', Bm, W, u))
                if record_F:                                                              # q 更新后（r 固定）的下界
                    tr_.append(self._elbo(r, logr, self._resp(u, P, ld, Bm, m, Vm, logpA)[2], k, m, Vm, Q, gamma, logpA))
            r, logr, e = self._resp(u, P, ld, Bm, m, Vm, logpA)
            Fd = self._elbo(r, logr, e, k, m, Vm, Q, gamma, logpA)
            if record_F:
                tr_.append(Fd); Ftr.append(torch.stack(tr_))
            F.append(Fd); ms.append(m); Vs.append(Vm); rs.append(r)
        Fs = torch.stack(F, 1)                                                                           # (C, nD)
        pD = torch.softmax(self.logpD[None] + Fs, 1)
        pA_post = sum(pD[:, Dk][None, None] * rs[Dk] for Dk in range(self.nD))                         # (4a, n, C) 模式加权的私有责任度
        return dict(pD=pD, F=Fs, m=ms, V=Vs, rA=pA_post, Ftr=Ftr)

    def increment(self, inf):
        """→ (Δ_L, Δ_A)（标准化传输单位，(C,)）"""
        if self.branch == 'L1':
            return inf['pD'][:, 1] * inf['m'][1][:, 0], inf['pD'][:, 2] * inf['m'][2][:, 0]
        return inf['pD'][:, 1] * inf['m'][1][:, 0], inf['pD'][:, 1] * inf['m'][1][:, 1]


# ============================== 在线流 ==============================
def run_stream(f, model, st, d, s, gamma, rec=None, check=None):
    """先评分、再推断、提交状态（只影响下一批）。→ (窗口分数, d, s)"""
    src = model.src; sw, sl = src.sig[:, 0], src.sig[:, 1]
    S_out = []
    for b0 in range(0, st.n, B):
        t0 = time.time()
        x, sd = st.win[b0:b0 + B], st.sd[b0:b0 + B]
        y = raw_features(f, x, sd, d, s)
        u, miss = src.std(y)
        Sc = model.score(u, miss)                                                                        # (n, C)
        S_out.append(Sc.mean(1).cpu())
        t1 = time.time()
        inf = model.infer(u, miss, gamma, record_F=check is not None)
        dL, dA = model.increment(inf)
        d = d + sw * dL; s_new = s + sl * dA
        clip = int(((s_new > S_CLIP) | (s_new < -S_CLIP)).sum()); s = s_new.clamp(-S_CLIP, S_CLIP)
        if check is not None:
            check['n_batches'] += 1
            for Ft in inf['Ftr']:
                check['F_decrease_max'] = max(check['F_decrease_max'], float((Ft[:-1] - Ft[1:]).clamp_min(0).max() / (Ft.abs().max() + 1e-300)))
            check['resp_sum_err'] = max(check['resp_sum_err'], float((inf['rA'].sum(0) - 1).abs().max()))
            check['nonfinite'] += int(not (torch.isfinite(Sc).all() and torch.isfinite(d).all() and torch.isfinite(s).all()))
            check['s_clip'] += clip
        if rec is not None:
            rec['S'].append(Sc.mean(1).cpu()); rec['S_noR'].append(model.score(u, miss, resid=False).mean(1).cpu())
            rec['R'].append((y[..., 2] ** 2 + y[..., 3] ** 2).mean(1).cpu())
            pnA = 1 - torch.exp(-Sc)                                                                     # 评分时 P(A≠0 | u)
            rec['pnA'].append(pnA.mean(1).float().cpu()); rec['pnA_frac'].append((pnA > 0.5).float().mean(1).cpu())
            post = 1 - inf['rA'][0]                                                                      # 批推断后的私有异常责任度
            rec['post_nA'].append(post.mean(1).float().cpu())
            rec['pD'].append(inf['pD'].float().cpu()); rec['dL'].append(dL.float().cpu()); rec['dA'].append(dA.float().cpu())
            rec['d'].append((d / sw).float().cpu()); rec['s'].append((s / sl).float().cpu())
            rec['cooc'].append(((inf['pD'][:, 1:].sum(1) > 0.5)[None] & (post > 0.5)).any(0).float().cpu())   # 本批该通道：漂移模式占优且有窗口私有后验 > 0.5
            rec['t_score'].append(t1 - t0); rec['t_infer'].append(time.time() - t1); rec['clip'].append(clip)
    return torch.cat(S_out).numpy(), d, s


def setup(ds, ent, bb, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    L = INPUT_WIN[bb]
    D = PD.load_entity(ds, ent, L)
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, DEV)
    for p in f.parameters():
        p.requires_grad_(False)
    if bb == 'TIMESNET' and not bool(getattr(sys.modules.get('models.timesnet.modeling_timesnet'), 'STRICT_PER_SAMPLE', False)):
        raise RuntimeError('TimesNet 必须经 benchmark/code/strict_tn.py 包装运行（严格因果口径）')
    S, raw = split_streams(D, L, PD.test_continues_train(ds, ent))
    return D, f, S, raw, L


def wsum(f):
    return float(sum(p.double().sum() for p in f.parameters()))


def get_source(f, S, ds, ent, bb, seed):
    p = f'{OUT}/source/{ds}/{bb}/seed{seed}/{ent}.pt'
    if os.path.isfile(p):
        return Source.load(p), True
    src = fit_source(f, S, seed); src.diag['val_response'] = val_response_check(f, src, S['val'], seed)
    os.makedirs(os.path.dirname(p), exist_ok=True); src.save(p)
    return src, False


# ============================== 入口 ==============================
def online(ds, ent, bb, seed, branch):
    t0 = time.time(); D, f, S, raw, L = setup(ds, ent, bb, seed); ws0 = wsum(f)
    src, cached = get_source(f, S, ds, ent, bb, seed); t_src = time.time() - t0
    model = Model(src, branch); gamma = 1.0 / max(L, 64); C = S['val'].win.shape[2]
    d = torch.zeros(C, dtype=torch.float64, device=DEV); s = torch.zeros_like(d)
    chk = dict(n_batches=0, F_decrease_max=0.0, resp_sum_err=0.0, nonfinite=0, s_clip=0)
    vrec = {k: [] for k in ('S', 'S_noR', 'R', 'pnA', 'pnA_frac', 'post_nA', 'pD', 'dL', 'dA', 'd', 's', 'cooc', 't_score', 't_infer', 'clip')}
    trec = {k: [] for k in vrec}
    val, d, s = run_stream(f, model, S['val'], d, s, gamma, vrec, chk)                                # 验证流：先评分后推断
    tst, d, s = run_stream(f, model, S['test'], d, s, gamma, trec, chk)                               # 测试继承验证结束状态
    od = f'{OUT}/{branch}/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    cat = lambda R, k: torch.cat(R[k]).numpy() if R[k][0].dim() else np.array(R[k])
    stk = lambda R, k: torch.stack(R[k]).numpy()
    np.savez_compressed(f'{od}/{ent}.npz', test_S=tst, val_S=val, test_labels=np.asarray(D['test_labels']).astype(np.int8),
                        **{f'{p}_{k}': cat(R, k) for p, R in (('val', vrec), ('test', trec)) for k in ('S_noR', 'R', 'pnA', 'pnA_frac', 'post_nA')},
                        **{f'{p}_{k}': stk(R, k) for p, R in (('val', vrec), ('test', trec)) for k in ('pD', 'dL', 'dA', 'd', 's', 'cooc')})
    info = dict(ds=ds, entity=ent, backbone=bb, seed=seed, branch=branch, L=L, gamma=gamma, n_var=C, source_cached=cached,
                strict_timesnet=bool(getattr(sys.modules.get('models.timesnet.modeling_timesnet'), 'STRICT_PER_SAMPLE', False)),
                checks=dict(chk, backbone_unchanged=wsum(f) == ws0), sec_total=round(time.time() - t0, 1), sec_source_or_load=round(t_src, 1),
                ms_per_batch_score=1000 * float(np.mean(trec['t_score'])), ms_per_batch_infer=1000 * float(np.mean(trec['t_infer'])),
                state_floats=2 * C, test_contiguous=PD.test_continues_train(ds, ent))
    json.dump(info, open(f'{od}/{ent}.json', 'w'), indent=1); print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
    ap.add_argument('--branch', choices=['L0', 'L1']); ap.add_argument('--controlled', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.controlled:
        import controlled
        controlled.main(a.ds, a.entity, a.backbone, a.seed)
    else:
        online(a.ds, a.entity, a.backbone, a.seed, a.branch)
