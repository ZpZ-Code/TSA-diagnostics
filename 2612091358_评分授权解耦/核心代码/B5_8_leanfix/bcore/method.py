"""B5_8_leanfix：B5_7_lean 的正式候选版（2026-12-09）。相对 B5_7_lean 只修正振幅见证的历史片段：
  (1) 片段以窗口自身末点结尾，无负索引回绕（审计 诊断/2612091112_在线时序审计/ 的问题 1）；
  (2) 每段流的开头用真实的、连续的历史初始化，凑不满 64 个真实点的片段不参与该批统计（问题 2）。
其余与 B5_7_lean 相同。以下为 B5_7_lean 的说明：

B5_7_lean：B5_5 去掉形状见证网络与 kl 测量后的精简骨架（依据：2026-12-08 归因分析，
随机见证网络 / 只用振幅检查只差 3 格，kl≡1 反而 +4；两者合起来种子 0 为 212，与 B5_5 持平）。

测试流按批（256 个窗口）先打分、再适应。四个部件：

M1 振幅见证（动态视角）
    每个窗口取以其最后一点结尾的 64 点片段，逐通道去掉最小二乘直线（水平与趋势），残差标准差的对数即对数振幅 v。
    每批逐通道检验：本批 v 的均值要落在训练+验证上同一批统计量的 [1−W_Q, W_Q] 分位区间内（双侧：变得过于平静，
    如卡死，也算异常），区间随交叉授权扩展。判决 a_c ∈ {0, 1}。只读原始数据，不受任何适应动作影响。

M2 跟随器（坐标视角）
    每通道一个正常水平 m：a_c = 1 时移到本批水平，否则不动，没有速度上限。骨干看到 x − o，o = m 超出训练范围的部分。

B4 交叉授权
    批水平落在正常带 |l − m| <= z·sd 内的通道（坐标视角判正常），把本批对数振幅并入振幅区间（动态视角学到新工况）。
    两个视角都不能批准自己的更新。

M3 水平证据
    S_c = e_c + (1 − a_c) · Δl_c²，Δl：窗口水平超出正常带 m ± z·sd 的距离；动态正常时豁免（正常工况在移动）。
    对所有骨干相同：窗口归一化的骨干（PatchTST、iTransformer）看不见水平，能看见水平的骨干也从中受益。

B5 保序流 + 相依见证（flow.py）
    骨干前逐通道的保序流是唯一在线学习的部件（每批 Adam 一步），只从相依见证判为"通道关系正常"的窗口学习；
    相依见证读原始数据，不经过跟随器坐标，也不经过流。
"""
import numpy as np
import torch

from .flow import OrderPreservingFlow, DependenceWitness
from .data import WIN

B = 256                       # 测试批大小
SEG = 64                      # 振幅见证的片段长度

# ---- 全局配置（所有数据集、骨干共用一套）----
W_Q = 0.995       # M1 接受范围：训练+验证批统计量的 [1-W_Q, W_Q] 分位
S_MIN = 0.01      # 对数振幅的下限（残差标准差不小于它）
SK = 8            # M2 正常带宽 sd = max(sd0, 1.4826 × 最近 SK 个批水平增量的中位数)
N_BLOCKS = 8      # 批水平 = 各块中位数的中位数
FLOW_K, FLOW_LR = 16, 0.01                     # B5 保序流段数与步长
CHUNK = 256


def _q(x, q):
    """沿第 0 维取分位；超过 torch 尺寸上限时等距抽行"""
    if x.numel() > 8_000_000:
        x = x[torch.linspace(0, len(x) - 1, 8_000_000 // x.shape[1]).long()]
    return torch.quantile(x, q, 0)


def log_amplitude(X, chunk=1024):
    """X (N, SEG, C) -> 逐通道去掉最小二乘直线后的残差标准差的对数 (N, C)"""
    out = []
    for i in range(0, len(X), chunk):
        Xi = X[i:i + chunk]
        t = torch.linspace(-1, 1, Xi.shape[1], device=Xi.device)[None, :, None]
        mu = Xi.mean(1, keepdim=True)
        slope = ((Xi - mu) * t).sum(1, keepdim=True) / (t ** 2).sum()
        out.append(torch.log((Xi - mu - slope * t).std(1, keepdim=True).clamp_min(S_MIN)).squeeze(1))
    return torch.cat(out)


def window_level(x, tail=0):
    return (x[:, -tail:] if tail else x).mean(1)


def batch_level(x, n_blocks=N_BLOCKS):
    """批的稳健水平：分块取逐通道中位数，再对各块取中位数。(C,)"""
    blocks = torch.tensor_split(torch.arange(x.shape[0], device=x.device), min(n_blocks, x.shape[0]))
    return torch.stack([x[i].reshape(-1, x.shape[-1]).median(0).values for i in blocks]).median(0).values


class Follower:
    """M2：每通道一个正常水平，只在见证授权时移动"""

    def __init__(self, m0, sd0):
        self.m, self.sd0 = m0.clone(), sd0
        self.inn, self.prev, self.sd = [], None, sd0

    def update(self, level, a):
        self.m = torch.where(a > 0, level, self.m)
        if self.prev is not None:
            self.inn = (self.inn + [(level - self.prev).abs()])[-SK:]
        self.prev = level.clone()
        if len(self.inn) >= 4:
            self.sd = torch.maximum(self.sd0, 1.4826 * torch.stack(self.inn).median(0).values)


class B58:
    def __init__(self, backbone, n_var, device, seed=0, key='', test_contiguous=False):
        """test_contiguous：测试段是否紧接训练 / 验证段（data.test_continues_train）。只决定测试流的历史能否接上验证段尾部。"""
        self.f, self.n_var, self.device, self.seed, self.key = backbone, n_var, device, seed, key
        self.test_contiguous = test_contiguous
        self.tail = int(getattr(backbone, 'tail', 0) or 0)
        self.offset = torch.zeros(n_var, device=device)
        self.vadm_lo = self.vadm_hi = None
        self.t, self.log = 0, dict(a_mean=[], offset_ch=[], learn_frac=[])

    # ---------------- 骨干误差（保序流之后，残差换回原始单位）----------------
    def _flow_err(self, xin):
        y, sl = self.flow(xin)
        e = ((self.f(y) - y) / sl) ** 2
        return e.mean(1) if not self.tail else e[:, -self.tail:].mean(1)

    @torch.no_grad()
    def _recon(self, x):
        return torch.cat([self._flow_err(x[i:i + CHUNK] - self.offset) for i in range(0, x.shape[0], CHUNK)])

    # ---------------- M1 振幅见证 ----------------
    def _segs(self, pts, ends):
        return pts[ends[:, None] - torch.arange(SEG - 1, -1, -1, device=self.device)[None]]

    def _begin_stream(self, prev):
        """一段流开始：prev = 这段流之前真实存在且连续的点（逐点序列），没有则为 None（历史从空开始）。
        第一批到来时再补上第一个窗口自身在末点之前的 WIN-1 个点（这些点属于本段流，先于该窗口的末点到达）。"""
        self.hist = (prev[-(SEG - 1):] if prev is not None else torch.zeros(0, self.n_var)).to(self.device)
        self._lead = True

    @torch.no_grad()
    def _witness(self, x):
        """每个窗口取以其最后一个点结尾的 SEG 点片段（因果）；只用凑满 SEG 个真实点的片段（流开头的预热期）"""
        if self._lead:
            self.hist = torch.cat([self.hist, x[0, -WIN:-1]])[-(SEG - 1):]; self._lead = False
        pts = torch.cat([self.hist, x[:, -1]])
        ends = len(self.hist) + torch.arange(x.shape[0], device=self.device)
        ends = ends[ends >= SEG - 1]
        assert len(ends) > 0, 'no window with a complete history in this batch'
        vm = log_amplitude(self._segs(pts, ends)).mean(0)
        vlo, vhi = self.v_lo, self.v_hi
        if self.vadm_lo is not None:
            vlo, vhi = torch.minimum(vlo, self.vadm_lo), torch.maximum(vhi, self.vadm_hi)
        return dict(a=((vm >= vlo) & (vm <= vhi)).float(), vm=vm)

    # ---------------- B4 交叉授权 ----------------
    @torch.no_grad()
    def _admit(self, x, w):
        """批水平在正常带内的通道（坐标视角判正常）把本批对数振幅并入振幅区间（动态视角学新工况）"""
        inside = (batch_level(x) - self.F.m).abs() <= self.z * self.F.sd
        if not inside.any():
            return
        vm = w['vm']
        if self.vadm_lo is None:
            self.vadm_lo = torch.where(inside, vm, self.v_lo); self.vadm_hi = torch.where(inside, vm, self.v_hi)
        else:
            self.vadm_lo = torch.where(inside, torch.minimum(self.vadm_lo, vm), self.vadm_lo)
            self.vadm_hi = torch.where(inside, torch.maximum(self.vadm_hi, vm), self.vadm_hi)

    def _push(self, x):
        self.hist = torch.cat([self.hist, x[:, -1]])[-(SEG - 1):]

    def _set_offset(self):
        m = self.F.m
        self.offset = m - torch.minimum(torch.maximum(m, self.lo_b), self.hi_b)

    # ---------------- 标定（只用训练段与验证段，一次）----------------
    @torch.no_grad()
    def calibrate(self, val, train, log=print):
        dev = self.device
        tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
        # B5 保序流（恒等起点）与相依见证的阈值（验证窗口残差的 99% 分位）
        sub = tr_pts[torch.linspace(0, len(tr_pts) - 1, min(len(tr_pts), 200000)).long()]
        self.flow = OrderPreservingFlow(torch.quantile(sub, 0.001, 0).to(dev), torch.quantile(sub, 0.999, 0).to(dev), FLOW_K).to(dev)
        self.flow_opt = torch.optim.Adam(self.flow.parameters(), lr=FLOW_LR)
        self.cw = DependenceWitness(tr_pts, dev)
        vv = val[torch.linspace(0, len(val) - 1, min(len(val), 8192)).long()].to(dev)
        self.cw_tau_w = torch.quantile(self.cw.residual(vv).mean(1), 0.99)
        # M1 振幅区间：训练+验证上逐批（256 窗，步长 64）对数振幅均值的分位
        tr_d, va_pts = tr_pts.to(dev), torch.cat([val[0, :-1], val[:, -1]]).float().to(dev)
        vt = log_amplitude(self._segs(tr_d, torch.arange(SEG - 1, len(tr_d), device=dev)))
        vv = log_amplitude(self._segs(va_pts, torch.arange(SEG - 1, len(va_pts), device=dev)))
        bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), 64)])
        Dv = torch.cat([bm(vt), bm(vv)])
        self.v_lo, self.v_hi = _q(Dv, 1 - W_Q), _q(Dv, W_Q)
        # M2：训练段批水平的熟悉范围、噪声尺度，起点 = 训练段末尾
        L = torch.stack([batch_level(train[i:i + B].to(dev)) for i in range(0, len(train) - B + 1, B)])
        self.lo_b, self.hi_b = torch.quantile(L, 0.005, 0), torch.quantile(L, 0.995, 0)
        hw = ((self.hi_b - self.lo_b) / 2).clamp_min(0.05)
        sd0 = torch.maximum(1.4826 * (L[1:] - L[:-1]).abs().median(0).values, 0.02 * hw)
        mk = lambda: Follower(L[-1], sd0)
        # 验证段按测试流的方式走一遍（验证段是训练段最后 20%，与训练段连续，历史接训练段尾部）
        self._begin_stream(tr_pts)
        vb = [val[i:i + B].to(dev) for i in range(0, len(val), B)]
        Wv = []
        for x in vb:
            Wv.append(self._witness(x)); self._push(x)
        hist_after_val = self.hist
        # 正常带系数 z：验证段后半 |窗口水平 - m| / sd 的 99% 分位（跟随器在前半段预热）
        F = mk(); h = max(1, len(vb) // 2); R = []
        for i, x in enumerate(vb):
            if i >= h:
                R.append((window_level(x, self.tail) - F.m).abs() / F.sd)
            F.update(batch_level(x), Wv[i]['a'])
        self.z = _q(torch.cat(R), 0.99) if R else torch.full((self.n_var,), 3.0, device=dev)
        # 验证分数（阈值来源，前序计算），跟随器随后接着进入测试流
        self.F = mk(); self._set_offset()
        vs = []
        for i, x in enumerate(vb):
            vs.append(self._evidence(x, Wv[i]))
            self.F.update(batch_level(x), Wv[i]['a']); self._set_offset()
        # 测试流：只有测试段紧接验证段时，历史才接验证段尾部；否则从空开始，不伪造连续历史
        self._begin_stream(hist_after_val if self.test_contiguous else None)
        vs = torch.cat(vs); self.val_ch = vs.cpu().numpy()
        self.cal = dict(z_median=float(self.z.median()))
        log(f'[calib] z {self.cal["z_median"]:.2f}')
        return vs.mean(1).cpu().numpy()

    # ---------------- M3 打分 ----------------
    @torch.no_grad()
    def _evidence(self, x, w):
        dl = torch.relu((window_level(x, self.tail) - self.F.m).abs() - self.z * self.F.sd)
        return self._recon(x) + (1 - w['a']) * dl ** 2

    @torch.no_grad()
    def score(self, x):
        self._w = self._witness(x)
        self._sch = self._evidence(x, self._w)          # (B, C) 逐通道分数，现场集按通道评测时输出
        return self._sch.mean(1)

    # ---------------- 适应（打分之后）----------------
    @torch.no_grad()
    def adapt(self, x):
        a = self._w['a']
        self._admit(x, self._w)                                    # B4：坐标视角授权动态视角
        self.F.update(batch_level(x), a)                           # M2：动态视角授权坐标视角
        self._set_offset(); self._push(x); self.t += 1
        # B5：相依见证（读原始数据）整窗口授权保序流学习
        cr = self.cw.residual(x)
        wgt = (cr.mean(1, keepdim=True) <= self.cw_tau_w).float().expand(-1, cr.shape[1])
        self.log['learn_frac'].append(float(wgt.mean()))
        if wgt.sum() > 0:
            with torch.enable_grad():
                loss = (self._flow_err(x - self.offset) * wgt).sum() / wgt.sum()
                if torch.isfinite(loss):
                    self.flow_opt.zero_grad(); loss.backward(); self.flow_opt.step()
        self.log['a_mean'].append(float(a.mean())); self.log['offset_ch'].append(int((self.offset != 0).sum()))

    def summary(self):
        return dict(learn_frac=float(np.mean(self.log['learn_frac'])), calib=self.cal,
                    a_mean=float(np.mean(self.log['a_mean'])), offset_channels_mean=float(np.mean(self.log['offset_ch'])))
