"""CoordinateAdapter：坐标适配器 T(X) = M(X − o)。

  o（offset）：跟随器水平 m 超出训练熟悉范围 [lo_b, hi_b] 的部分，o = m − clip(m, lo_b, hi_b)；只在 update 阶段随跟随器同步。
  M（保序流）：逐通道严格递增的分段线性映射，K 段等宽、两端线性外延，参数 θ（对数斜率，截断到 [−3, 3]）与 β；恒等起点。
               依据 Sklar 定理，逐通道严格递增变换不改变 copula：流能吸收单通道的边缘漂移，却改写不了通道间的相依结构。
接口：
  forward(x)      → (T(x), 局部斜率 M'(x − o))
  inverse(y)      → T⁻¹(y) = M⁻¹(y) + o（精确逆，辅助接口；Step 9：精确评分 / 精确损失不改善检测，正式评分与学习不用它）
  residual(x)     → 正式重构残差 R = ((f(T x) − T x) / M'(x − o))²（局部斜率度量，换回原始单位），在骨干的有效时间范围上平均
  residual_exact  → (x − T⁻¹(f(T x)))²（辅助）
  learn(x, w)     → 保序流 Adam 一步，损失 = 授权窗口上的 R 加权平均
"""
import torch
import torch.nn as nn

from .config import CHUNK


class OrderPreservingFlow(nn.Module):
    """与 B5_8 bcore/flow.py 的 OrderPreservingFlow 逐行相同"""

    def __init__(self, lo, hi, K):
        super().__init__()
        span = (hi - lo).clamp_min(1e-3)
        self.register_buffer('lo', lo - 0.25 * span)
        self.register_buffer('w', 1.5 * span / K)                     # 每通道的段宽 (C,)
        self.K = K
        self.theta = nn.Parameter(torch.zeros(K, len(lo)))            # 对数斜率 (K, C)
        self.beta = nn.Parameter(torch.zeros(len(lo)))

    def forward(self, x):
        """x (..., C) → y (..., C)，斜率 dM/dx (..., C)"""
        C = x.shape[-1]
        s = torch.exp(self.theta.clamp(-3, 3))
        y_left = self.lo + torch.cat([torch.zeros(1, C, device=x.device), torch.cumsum(s * self.w, 0)[:-1]])
        xf = x.reshape(-1, C)
        idx = torch.floor((xf - self.lo) / self.w).long().clamp(0, self.K - 1)
        e_left = self.lo + idx * self.w
        sl = s.gather(0, idx)
        y = y_left.gather(0, idx) + sl * (xf - e_left) + self.beta
        return y.reshape(x.shape), sl.reshape(x.shape)

    def inverse(self, y):
        """M⁻¹(y)：在 y − β 上找最大的 k 使左结点像 ℓ_k ≤ y − β（k 截断到 [0, K−1]），x = lo + k·w + (y − β − ℓ_k)/s_k（B5_11 已验证）"""
        C = y.shape[-1]
        s = torch.exp(self.theta.clamp(-3, 3))
        ell = self.lo + torch.cat([torch.zeros(1, C, device=s.device, dtype=s.dtype), torch.cumsum(s * self.w, 0)[:-1]])
        yf = y.reshape(-1, C) - self.beta
        k = (yf[:, None, :] >= ell[None, 1:, :]).sum(1)
        x = self.lo + k * self.w + (yf - ell.gather(0, k)) / s.gather(0, k)
        return x.reshape(y.shape)


class CoordinateAdapter:
    def __init__(self, backbone, anchor):
        self.f, self.A = backbone, anchor
        self.tail = int(getattr(backbone, 'tail', 0) or 0)

    # ---- 坐标 ----
    def forward(self, x, st):
        return st.flow(x - st.offset)

    def inverse(self, y, st):
        return st.flow.inverse(y) + st.offset

    def sync_offset(self, st):
        m = st.m
        st.offset = m - torch.minimum(torch.maximum(m, self.A.lo_b), self.A.hi_b)

    # ---- 残差 ----
    def _err(self, xin, flow):
        y, sl = flow(xin)
        e = ((self.f(y) - y) / sl) ** 2
        return e.mean(1) if not self.tail else e[:, -self.tail:].mean(1)

    @torch.no_grad()
    def residual(self, x, st):
        """(B, L, C) → (B, C)"""
        return torch.cat([self._err(x[i:i + CHUNK] - st.offset, st.flow) for i in range(0, x.shape[0], CHUNK)])

    @torch.no_grad()
    def residual_exact(self, x, st):
        y = self.forward(x, st)[0]
        e = (x - self.inverse(self.f(y), st)) ** 2
        return e.mean(1) if not self.tail else e[:, -self.tail:].mean(1)

    # ---- 学习 ----
    def learn(self, x, wgt, st):
        if wgt.sum() > 0:
            with torch.enable_grad():
                loss = (self._err(x - st.offset, st.flow) * wgt).sum() / wgt.sum()
                if torch.isfinite(loss):
                    st.opt.zero_grad(); loss.backward(); st.opt.step()
