"""MultiViewWitness：多视角见证。三种见证都只读原始数据与源域参照 / 在线状态，不读适配后的坐标，也不受保序流状态影响。

  见证     信息来源                           参照                                   授权对象（update 阶段）       评分阶段的用途
  水平     批水平（整批）/ 窗口水平（逐窗口）  跟随器正常带 m ± z·sd                  振幅区间扩展（交叉授权）      水平证据 dl²
  振幅     以窗口末点结尾的 SEG 点片段的        整批：[v_lo, v_hi] ∪ 已扩展的动态区间  跟随器更新（整批判决 a）      K1b：窗口 i 自身片段的局部振幅 ℓ_i
           去趋势对数振幅 ℓ                     逐窗口：[amp_lo − Δlo, amp_hi + Δhi]                                 是否落在源域逐点区间 + 在线扩展量内
                                                （Δ = 动态区间相对 [v_lo, v_hi] 的扩展量）                            （评分授权 ã_i，只用窗口 i 已到达的点）
  相依     窗口最后 DEP_TAIL 点在训练 CDF 下    训练段高斯 copula 精度矩阵 P、阈值 τ    保序流学习（逐窗口 0/1 权重）  不用于评分
           的正态分数 g_s
时序：observe（读原始数据）→ score（只用前缀合法的信息）→ authorise（三种授权都用更新前的状态）→ update。
"""
from dataclasses import dataclass

import torch

from .config import WIN, SEG, DEP_TAIL
from .ops import segments, log_amplitude, window_level, batch_level


# ---------------- 水平见证 ----------------
class LevelWitness:
    def __init__(self, anchor, tail):
        self.A, self.tail = anchor, tail

    def admit_mask(self, x, st):
        """整批：批水平落在正常带内的通道 → 授权振幅区间扩展"""
        return (batch_level(x) - st.m).abs() <= self.A.z * st.sd

    def excess2(self, x, st):
        """逐窗口：窗口水平超出正常带的距离的平方 dl² (B, C)"""
        return torch.relu((window_level(x, self.tail) - st.m).abs() - self.A.z * st.sd) ** 2


# ---------------- 振幅见证 ----------------
@dataclass
class AmpObs:
    hist: torch.Tensor          # 补上本段流第一批前导点后的历史（update 时写回）
    amps: torch.Tensor          # (n_valid, C) 有完整历史的窗口的对数振幅（按窗口顺序，属于本批最后 n_valid 个窗口）
    n_excl: int                 # 本批开头没有完整历史的窗口数（只在不连续测试流的第一批出现）
    vm: torch.Tensor            # (C,) 本批均值
    vlo: torch.Tensor           # 本批打分时有效的区间
    vhi: torch.Tensor
    a: torch.Tensor             # (C,) 整批判决


def k1b_authorisation(amps, n_excl, vlo, vhi, v_lo, v_hi, amp_lo, amp_hi, fallback, n_windows):
    """评分授权 K1b（Step 19；与 诊断/2612111654_时间记忆/timemem19.py 的 Auth.stream 'K1b' 分支逐式相同）：
    ã_i = 1[ℓ_i ∈ [amp_lo − Δlo, amp_hi + Δhi]]，ℓ_i = 窗口 i 末点结尾的 SEG 点片段的局部对数振幅；
    Δlo = max(v_lo − vlo, 0)、Δhi = max(vhi − v_hi, 0) 为打分时动态区间相对源域批区间的在线扩展量（对数振幅单位），原样平移到逐点区间。
    ã_i 只依赖窗口 i 自身的片段与打分前的状态，与计算批的划分无关。没有完整片段的窗口（只在不连续测试流的第一批）沿用 fallback。
    全部用 float64、闭区间比较：被振幅下限截断的平坦通道上 ℓ 与区间端点常恰为 log(S_MIN)。"""
    a = fallback[None].expand(n_windows, -1).clone()
    if len(amps):
        dlo = torch.clamp(v_lo.double() - vlo.double(), min=0); dhi = torch.clamp(vhi.double() - v_hi.double(), min=0)
        lo, hi = amp_lo.double() - dlo, amp_hi.double() + dhi
        x = amps.double()
        a[n_excl:] = ((x >= lo) & (x <= hi)).float()
    return a


class AmplitudeWitness:
    def __init__(self, anchor):
        self.A = anchor

    def interval(self, st):
        vlo, vhi = self.A.v_lo, self.A.v_hi
        if st.vadm_lo is not None:
            vlo, vhi = torch.minimum(vlo, st.vadm_lo), torch.maximum(vhi, st.vadm_hi)
        return vlo, vhi

    def observe(self, x, st):
        """每个窗口取以其最后一点结尾的 SEG 点片段；只用凑满 SEG 个真实点的片段。不写状态。"""
        hist = st.hist
        if st.lead:
            hist = torch.cat([hist, x[0, -WIN:-1]])[-(SEG - 1):]
        pts = torch.cat([hist, x[:, -1]])
        ends = len(hist) + torch.arange(x.shape[0], device=x.device)
        ends = ends[ends >= SEG - 1]
        assert len(ends) > 0, 'no window with a complete history in this batch'
        amps = log_amplitude(segments(pts, ends))
        vm = amps.mean(0)
        vlo, vhi = self.interval(st)
        return AmpObs(hist=hist, amps=amps, n_excl=x.shape[0] - len(amps), vm=vm, vlo=vlo, vhi=vhi, a=((vm >= vlo) & (vm <= vhi)).float())

    def scoring_authorisation(self, obs, fallback, n_windows):
        A = self.A
        return k1b_authorisation(obs.amps, obs.n_excl, obs.vlo, obs.vhi, A.v_lo, A.v_hi, A.amp_lo, A.amp_hi, fallback, n_windows)

    def expand(self, st, vm, inside):
        """交叉授权：水平见证判正常的通道把本批对数振幅并入动态区间"""
        if not inside.any():
            return
        if st.vadm_lo is None:
            st.vadm_lo = torch.where(inside, vm, self.A.v_lo); st.vadm_hi = torch.where(inside, vm, self.A.v_hi)
        else:
            st.vadm_lo = torch.where(inside, torch.minimum(st.vadm_lo, vm), st.vadm_lo)
            st.vadm_hi = torch.where(inside, torch.maximum(st.vadm_hi, vm), st.vadm_hi)


# ---------------- 相依见证 ----------------
def dependence_residual(cop, x, tail=DEP_TAIL):
    """x (B, L, C) 窗口 → (B, C)：最后 tail 个点上标准化条件残差平方 ((g_s P)_c / √P_cc)² 的平均（与 B5_8 flow.DependenceWitness.residual 逐行相同）"""
    B, L, C = x.shape
    xs = x[:, -tail:].reshape(-1, C)
    g = cop.gauss(xs)[:, cop.keep]
    r = torch.zeros(xs.shape[0], C, device=x.device)
    r[:, cop.keep] = ((g @ cop.P) / cop.d) ** 2
    return r.reshape(B, -1, C).mean(1)


def rank_gauss(pts):
    """批内中秩正态分数 g_t（只用于诊断分解）"""
    N = pts.shape[0]
    s = pts.sort(0).values.T.contiguous(); v = pts.T.contiguous()
    lo = torch.searchsorted(s, v, right=False); hi = torch.searchsorted(s, v, right=True)
    return torch.special.ndtri(((lo + hi + 1).to(pts.dtype) / 2 - 0.5) / N).T


class DependenceWitness:
    def __init__(self, anchor):
        self.A = anchor

    def residual(self, x):
        return dependence_residual(self.A.copula, x)

    def learn_weights(self, x):
        """逐窗口整窗授权：窗口相依残差的通道均值 ≤ τ → 权重 1"""
        cr = self.residual(x)
        return cr, (cr.mean(1, keepdim=True) <= self.A.dep_tau).float().expand(-1, cr.shape[1])

    @torch.no_grad()
    def decompose(self, x, tail=DEP_TAIL):
        """诊断接口（Step 11，不参与算法）：A = P·diag(1/√diag P)，u = g_t A，v = (g_s − g_t) A，
        逐点 D = (g_s A)² = u² + v² + 2uv。x 为本批步长 1 的连续窗口；返回窗口级 (B, C) 的 rank=u²、ref=v²、cross=2uv、orig。"""
        cop = self.A.copula
        pts = torch.cat([x[0, -tail:-1], x[:, -1]])
        k = cop.keep
        gs = cop.gauss(pts).to(pts.dtype)[:, k]; gt = rank_gauss(pts)[:, k]
        Am = cop.P / cop.d[None, :]
        u = gt @ Am; v = (gs - gt) @ Am
        out = {}
        for name, val in (('rank', u ** 2), ('ref', v ** 2), ('cross', 2 * u * v), ('orig', ((gs @ cop.P) / cop.d) ** 2)):
            z = torch.zeros_like(pts); z[:, k] = val
            cs = torch.cat([torch.zeros(1, z.shape[1], device=z.device, dtype=z.dtype), z.cumsum(0)])
            out[name] = (cs[tail:tail + x.shape[0]] - cs[:x.shape[0]]) / tail
        return out


# ---------------- 组合 ----------------
@dataclass
class Authorisations:
    follow: torch.Tensor        # (C,)   振幅见证 → 跟随器
    admit: torch.Tensor         # (C,)   水平见证 → 振幅区间扩展
    learn: torch.Tensor         # (B, C) 相依见证 → 保序流学习权重
    dep_residual: torch.Tensor  # (B, C) 相依见证原始输出（记录用）


class MultiViewWitness:
    def __init__(self, anchor, tail):
        self.level, self.amplitude, self.dependence = LevelWitness(anchor, tail), AmplitudeWitness(anchor), DependenceWitness(anchor)

    def observe(self, x, st):
        return self.amplitude.observe(x, st)

    def scoring_authorisation(self, obs, st, n_windows):
        return self.amplitude.scoring_authorisation(obs, st.prev_auth, n_windows)

    def authorise(self, x, obs, st):
        """三种授权都只用更新前的状态与本批原始数据，彼此不依赖，所以可以在任何更新之前一次算完"""
        cr, wgt = self.dependence.learn_weights(x)
        return Authorisations(follow=obs.a, admit=self.level.admit_mask(x, st), learn=wgt, dep_residual=cr)
