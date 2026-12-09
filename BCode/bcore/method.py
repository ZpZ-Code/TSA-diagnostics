"""B5_5 主线方法：冻结骨干 + 由不变见证授权的测试时适应。

测试流按批（256 个窗口）先打分、再适应。五个部件：

M1 形状见证（witness.py）
    每批逐通道做两样本检验：本批片段形状表示到"训练参照 ∪ 已接纳测试动态"的 kNN 距离的批均值，以及本批对数振幅
    均值，都要落在训练+验证上同一批统计量的范围内（双侧：信号变得过于简单，如卡死，也算异常）。
    判决 a_c ∈ {0, 1}。

M2 跟随器（坐标视角）
    每通道一个正常水平 m：见证接受本批动态（a_c = 1）时 m 移到本批水平，拒绝时不动，没有速度上限。
    骨干看到的是 x - o，o = m 超出训练范围的部分。

B4 交叉授权
    批水平落在已授权正常带 |l - m| <= z·sd 内的通道（坐标视角判正常），把本批的动态表示并入见证的 kNN 参照，
    并扩宽振幅区间（动态视角学到新的运行模式）。两个视角都不能批准自己的更新。

M3 水平证据
    S_c = e_c + kl_c · (1 - a_c) · Δl_c²
    Δl：窗口水平超出正常带 m ± z·sd 的距离；只在见证不担保本批动态时计入（动态正常的水平变化 = 正常工况在移动）。
    kl：在验证集上测得的骨干对水平平移的不敏感度（1 = 完全看不见水平）。

B5 保序流 + 相依见证（flow.py）
    骨干前逐通道的保序流是唯一在线学习的部件（每批 Adam 一步）。它只从相依见证认为"整窗口通道关系正常"的窗口学习；
    相依见证读原始数据，不经过跟随器的坐标，也不经过流（授权量对所有适应动作都不变）。
"""
import os

import numpy as np
import torch

from .flow import OrderPreservingFlow, DependenceWitness
from .witness import Witness, train_witness, embed, knn_dist, SEG

B = 256                       # 测试批大小
CKPT = os.environ.get('BCODE_CKPT', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ckpt'))

# ---- 全局配置（所有数据集、骨干共用一套）----
W_Q = 0.995       # M1 接受范围：训练+验证批统计量的 [1-W_Q, W_Q] 分位
W_REF = 4000      # M1 kNN 参照中保留的训练片段数
W_STEPS = 3000    # M1 训练步数
BANK = 4096       # B4 已接纳测试动态的记忆容量（片段）
SK = 8            # M2 正常带宽 sd = max(sd0, 1.4826 × 最近 SK 个批水平增量的中位数)
N_BLOCKS = 8      # 批水平 = 各块中位数的中位数
BAND_Q, BAND_FLOOR, CAL_N = 0.005, 0.1, 2048   # M3 测 kl 用的平移幅度与样本数
FLOW_K, FLOW_LR = 16, 0.01                     # B5 保序流段数与步长
CHUNK = 256


def _q(x, q):
    """沿第 0 维取分位；超过 torch 尺寸上限时等距抽行"""
    if x.numel() > 8_000_000:
        x = x[torch.linspace(0, len(x) - 1, 8_000_000 // x.shape[1]).long()]
    return torch.quantile(x, q, 0)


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


class B55:
    def __init__(self, backbone, n_var, device, seed=0, key=''):
        self.f, self.n_var, self.device, self.seed, self.key = backbone, n_var, device, seed, key
        self.tail = int(getattr(backbone, 'tail', 0) or 0)
        self.offset = torch.zeros(n_var, device=device)
        self.Fbank = self.Mbank = self.vadm_lo = self.vadm_hi = None
        self.t, self.log = 0, dict(a_mean=[], offset_ch=[], learn_frac=[])

    # ---------------- 骨干误差（保序流之后，残差换回原始单位）----------------
    def _flow_err(self, xin):
        y, sl = self.flow(xin)
        e = ((self.f(y) - y) / sl) ** 2
        return e.mean(1) if not self.tail else e[:, -self.tail:].mean(1)

    @torch.no_grad()
    def _recon(self, x):
        return torch.cat([self._flow_err(x[i:i + CHUNK] - self.offset) for i in range(0, x.shape[0], CHUNK)])

    # ---------------- M1 形状见证 ----------------
    def _segs(self, pts, ends):
        return pts[ends[:, None] - torch.arange(SEG - 1, -1, -1, device=self.device)[None]]

    @torch.no_grad()
    def _witness(self, x):
        """每个窗口取以其最后一个点结尾的 SEG 点片段（因果）"""
        pts = torch.cat([self.hist, x[:, -1]])
        E, v = embed(self.W, self._segs(pts, len(self.hist) - 1 + torch.arange(x.shape[0], device=self.device)))
        Fq = (E - self.mu_e) / self.sd_e
        d = self._knn_union(Fq) if self.Fbank is not None and len(self.Fbank) else knn_dist(Fq, self.Fref)
        dm, vm = d.mean(0), v.mean(0)
        vlo, vhi = self.v_lo, self.v_hi
        if self.vadm_lo is not None:
            vlo, vhi = torch.minimum(vlo, self.vadm_lo), torch.maximum(vhi, self.vadm_hi)
        ok = (dm <= self.s_hi) & (vm >= vlo) & (vm <= vhi)
        return dict(a=ok.float(), Fq=Fq, vm=vm)

    @torch.no_grad()
    def _knn_union(self, Fq, k=10):
        """逐通道到"训练参照 ∪ 该通道已接纳的测试动态"的 kNN 距离"""
        out = torch.empty(Fq.shape[0], Fq.shape[1], device=Fq.device)
        for c in range(Fq.shape[1]):
            dtr = torch.cdist(Fq[:, c], self.Fref[:, c])
            dte = torch.cdist(Fq[:, c], self.Fbank[:, c]) + torch.where(self.Mbank[:, c], 0.0, float('inf'))[None]
            out[:, c] = torch.cat([dtr, dte], 1).topk(k, largest=False).values.mean(1)
        return out

    # ---------------- B4 交叉授权 ----------------
    @torch.no_grad()
    def _admit(self, x, w):
        """批水平在正常带内的通道（坐标视角判正常）把本批动态并入见证参照（动态视角学新工况）"""
        inside = (batch_level(x) - self.F.m).abs() <= self.z * self.F.sd
        if not inside.any():
            return
        sel = torch.arange(0, x.shape[0], 16, device=self.device)
        F_new, M_new = w['Fq'][sel], inside[None].expand(len(sel), -1)
        if self.Fbank is None:
            self.Fbank, self.Mbank = F_new, M_new.clone()
        else:
            self.Fbank = torch.cat([self.Fbank, F_new])[-BANK:]
            self.Mbank = torch.cat([self.Mbank, M_new])[-BANK:]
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
        # M1 形状见证：只在训练段上训练（按实体、种子缓存）
        ck = f'{CKPT}/witness_{self.key}_s{self.seed}.pt'
        self.W = Witness(self.n_var).to(dev)
        if os.path.isfile(ck):
            self.W.load_state_dict(torch.load(ck, map_location='cpu'))
        else:
            with torch.enable_grad():
                net = train_witness(tr_pts.numpy(), self.n_var, steps=W_STEPS, device=dev, seed=self.seed, log=log)
            self.W.load_state_dict(net.state_dict())
            os.makedirs(CKPT, exist_ok=True)
            torch.save(net.state_dict(), ck + f'.tmp{os.getpid()}'); os.replace(ck + f'.tmp{os.getpid()}', ck)
        self.W.eval()
        # M1 参照与接受范围
        tr_d, va_pts = tr_pts.to(dev), torch.cat([val[0, :-1], val[:, -1]]).float().to(dev)
        g = torch.Generator().manual_seed(self.seed)
        et = torch.arange(SEG - 1, len(tr_d), device=dev)
        rt = et[torch.randperm(len(et), generator=g)[:W_REF].to(dev)].sort().values
        Er, _ = embed(self.W, self._segs(tr_d, rt))
        self.mu_e, self.sd_e = Er.mean(0), Er.std(0) + 1e-4
        self.Fref = (Er - self.mu_e) / self.sd_e
        Et, vt = embed(self.W, self._segs(tr_d, et))
        dt = knn_dist((Et - self.mu_e) / self.sd_e, self.Fref, tq=et, tr=rt)
        ev = torch.arange(SEG - 1, len(va_pts), device=dev)
        Ev, vv = embed(self.W, self._segs(va_pts, ev))
        dv = knn_dist((Ev - self.mu_e) / self.sd_e, self.Fref)
        bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), 64)])
        Ds, Dv = torch.cat([bm(dt), bm(dv)]), torch.cat([bm(vt), bm(vv)])
        self.s_hi = _q(Ds, W_Q)
        self.v_lo, self.v_hi = _q(Dv, 1 - W_Q), _q(Dv, W_Q)
        # M2：训练段批水平的熟悉范围、噪声尺度，起点 = 训练段末尾
        L = torch.stack([batch_level(train[i:i + B].to(dev)) for i in range(0, len(train) - B + 1, B)])
        self.lo_b, self.hi_b = torch.quantile(L, 0.005, 0), torch.quantile(L, 0.995, 0)
        hw = ((self.hi_b - self.lo_b) / 2).clamp_min(0.05)
        sd0 = torch.maximum(1.4826 * (L[1:] - L[:-1]).abs().median(0).values, 0.02 * hw)
        mk = lambda: Follower(L[-1], sd0)
        # M3：骨干对水平平移的不敏感度 kl（验证窗口上测）
        xv = val[torch.linspace(0, len(val) - 1, min(len(val), CAL_N)).long()].to(dev)
        lv = window_level(xv, self.tail)
        width = (torch.quantile(lv, 1 - BAND_Q, 0) - torch.quantile(lv, BAND_Q, 0)).clamp_min(BAND_FLOOR)
        med = lambda xp: self._recon(xp).median(0).values.clamp_min(1e-12)
        base = med(xv)
        self.kl = (2 * base / (med(xv + width) + med(xv - width))).clamp(0, 1)
        # 验证段按测试流的方式走一遍
        self.hist = tr_pts[-(SEG - 1):].to(dev)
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
            vs.append(self._evidence(x, Wv[i]).mean(1))
            self.F.update(batch_level(x), Wv[i]['a']); self._set_offset()
        self.hist = hist_after_val
        self.cal = dict(kl_mean=float(self.kl.mean()), z_median=float(self.z.median()))
        log(f'[calib] kl {self.cal["kl_mean"]:.2f} z {self.cal["z_median"]:.2f}')
        return torch.cat(vs).cpu().numpy()

    # ---------------- M3 打分 ----------------
    @torch.no_grad()
    def _evidence(self, x, w):
        dl = torch.relu((window_level(x, self.tail) - self.F.m).abs() - self.z * self.F.sd)
        return self._recon(x) + self.kl * (1 - w['a']) * dl ** 2

    @torch.no_grad()
    def score(self, x):
        self._w = self._witness(x)
        return self._evidence(x, self._w).mean(1)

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
