"""保序流与相依见证。

保序流：每个通道一个严格递增的分段线性映射（在训练范围上 K 段等宽，段外线性外延；参数为各段对数斜率 θ 与偏置 β），
初值为恒等（= 不适应）。依据 Sklar 定理，逐通道严格递增变换不改变 copula（通道间的相依结构），所以流能跟上
单个通道自身分布的漂移（平移、增益、非线性传感器漂移），却改写不了通道之间如何一起变化：破坏跨通道关系的异常，
无论多长、出现多少次，都学不进去。误差按原始单位计：流空间的残差除以该点的局部斜率，流不能靠压缩数据降低误差。

相依见证：每个通道用训练边缘分布映射为正态分数（秩 -> Φ⁻¹），相依模型是训练段的高斯 copula（精度矩阵 P）。
逐点逐通道：给定其余通道时该通道的标准化条件残差 (gP)_c / sqrt(P_cc) 的平方。它读原始数据，位于流的上游，
所以流的状态改变不了它的判断。
"""
import torch
import torch.nn as nn


class OrderPreservingFlow(nn.Module):
    def __init__(self, lo, hi, K):
        super().__init__()
        span = (hi - lo).clamp_min(1e-3)
        self.register_buffer('lo', lo - 0.25 * span)
        self.register_buffer('w', 1.5 * span / K)                     # 每通道的段宽 (C,)
        self.K = K
        self.theta = nn.Parameter(torch.zeros(K, len(lo)))            # 对数斜率 (K, C)
        self.beta = nn.Parameter(torch.zeros(len(lo)))

    def forward(self, x):
        """x (..., C) -> y (..., C)，斜率 dM/dx (..., C)"""
        C = x.shape[-1]
        s = torch.exp(self.theta.clamp(-3, 3))
        y_left = self.lo + torch.cat([torch.zeros(1, C, device=x.device), torch.cumsum(s * self.w, 0)[:-1]])
        xf = x.reshape(-1, C)
        idx = torch.floor((xf - self.lo) / self.w).long().clamp(0, self.K - 1)
        e_left = self.lo + idx * self.w
        sl = s.gather(0, idx)
        y = y_left.gather(0, idx) + sl * (xf - e_left) + self.beta
        return y.reshape(x.shape), sl.reshape(x.shape)


class DependenceWitness:
    """训练边缘分布下的高斯 copula 条件残差"""

    def __init__(self, tr_pts, device, n_ref=20000):
        idx = torch.linspace(0, len(tr_pts) - 1, min(len(tr_pts), n_ref)).long()
        self.ref = tr_pts[idx].to(device).sort(0).values.T.contiguous()          # (C, n)
        g = self.gauss(tr_pts[idx].to(device))
        self.keep = g.std(0) > 1e-3
        G = g[:, self.keep]
        S = torch.cov(G.T) + 1e-3 * torch.eye(G.shape[1], device=device)
        self.P = torch.linalg.inv(S)
        self.d = torch.sqrt(torch.diag(self.P))

    def gauss(self, x):
        """x (N, C) -> 训练边缘分布下的正态分数"""
        n = self.ref.shape[1]
        xt = x.T.contiguous()
        lo = torch.searchsorted(self.ref, xt, right=False); hi = torch.searchsorted(self.ref, xt, right=True)
        u = ((lo + hi).float() / 2 + 1) / (n + 2)
        return (torch.special.ndtri(u)).T

    def residual(self, x, tail=10):
        """x (B, L, C) 窗口 -> (B, C)：最后 tail 个点上条件残差平方的平均"""
        B, L, C = x.shape
        xs = x[:, -tail:].reshape(-1, C)
        g = self.gauss(xs)[:, self.keep]
        r = torch.zeros(xs.shape[0], C, device=x.device)
        r[:, self.keep] = ((g @ self.P) / self.d) ** 2
        return r.reshape(B, -1, C).mean(1)
