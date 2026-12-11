"""B5_15_xauth：水平 ↔ 振幅双向交叉授权的因子实验（Step 13，2026-12-10）。主线 B5_14_arch 源码不改，这里只覆盖 authorise。

两个动态参照：
  m（跟随器正常水平）的移动   F1 = 振幅见证整批判决 a 授权（原版）；F2 = 无条件跟随（每批每通道都移动）
  V^dyn（动态振幅区间）的扩展 A1 = 禁止扩展（只用静态标定区间）；A2 = 水平见证带内掩码 κ 授权（原版）；A3 = 无条件扩展
  F1A2 = B5_14_arch 原版。
  R    = 更新频率对照：跟随器与区间扩展都换成独立伯努利随机放行，逐通道概率取源域验证流上 a、κ 的放行率
         （按标定时验证流的原样过程重放得到，不读测试数据与标签；随机数种子 0，与数据无关）。

保持不变：源域参照与全部标定（含验证分数与阈值，所有分支相同）、保序流与相依见证授权、G2 评分授权公式（它读各分支自己的区间，
随状态自然变化）、G2 的回退 prev_auth（仍为振幅见证判决 a）、评分公式。各分支独立推进在线状态。

逐批记录（评分时的状态 = 本批更新前）：m、sd、有效振幅区间、offset、vm、a、静态区间下的判决 a_static、κ、实际跟随 / 扩展动作；
逐窗口：R、E = (1 − ã)·dl²（通道平均）、分数、相依学习权重 ω、相依残差。
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch')
from core import data as PD                                  # noqa: E402
from core.backbones import build_backbone, INPUT_WIN         # noqa: E402
from core.config import B, SEG                               # noqa: E402
from core.model import ArchTTA                               # noqa: E402
from core.ops import batch_level                             # noqa: E402
from core.state import Follower, OnlineState                 # noqa: E402

VARIANTS = {'F1A1': ('F1', 'A1'), 'F1A2': ('F1', 'A2'), 'F1A3': ('F1', 'A3'),
            'F2A1': ('F2', 'A1'), 'F2A2': ('F2', 'A2'), 'F2A3': ('F2', 'A3'), 'R': ('R', 'R')}


class XAuth(ArchTTA):
    def __init__(self, *a, variant='F1A2', **k):
        super().__init__(*a, **k)
        self.variant = variant
        self.fmode, self.amode = VARIANTS[variant]
        self.rec = []

    @torch.no_grad()
    def calibrate(self, val, train):
        out = super().calibrate(val, train)
        self.p_follow, self.p_admit = self._source_rates(val)
        self.gen = torch.Generator().manual_seed(0)
        return out

    @torch.no_grad()
    def _source_rates(self, val):
        """按 calibrate 中验证流的原样过程重放：振幅观测（历史接训练尾部）与验证评分时的跟随器（从 m0 起、由 a 授权），
        逐通道统计 a 与 κ（跟随器更新前）的放行率。只用源域数据。"""
        A, dev = self.anchor, self.device
        tmp = OnlineState(follower=Follower(A.m0, A.sd0), flow=None, opt=None, offset=None, hist=None)
        tmp.begin_stream(A.tr_tail, self.n_var, dev)
        aa, kk = [], []
        for i in range(0, len(val), B):
            x = val[i:i + B].to(dev)
            o = self.W.amplitude.observe(x, tmp)
            tmp.hist = torch.cat([o.hist, x[:, -1]])[-(SEG - 1):]; tmp.lead = False
            kk.append(self.W.level.admit_mask(x, tmp).float()); aa.append(o.a)
            tmp.follower.update(batch_level(x), o.a)
        return torch.stack(aa).mean(0), torch.stack(kk).mean(0)

    def _bern(self, p):
        return (torch.rand(p.shape, generator=self.gen) < p.cpu()).to(p.device)

    @torch.no_grad()
    def authorise(self, x, obs):
        auth = super().authorise(x, obs)
        st, A = self.state, self.anchor
        a_wit, k_wit = auth.follow.clone(), auth.admit.clone()
        if self.fmode == 'F2':
            auth.follow = torch.ones_like(a_wit)
        elif self.fmode == 'R':
            auth.follow = self._bern(self.p_follow).float()
        if self.amode == 'A1':
            auth.admit = torch.zeros_like(k_wit)
        elif self.amode == 'A3':
            auth.admit = torch.ones_like(k_wit)
        elif self.amode == 'R':
            auth.admit = self._bern(self.p_admit)
        self._wit = dict(a=a_wit, kappa=k_wit, a_static=((obs.vm >= A.v_lo) & (obs.vm <= A.v_hi)).float())
        return auth

    def step(self, x):
        st = self.state
        pre = dict(m=st.m.clone(), sd=st.sd.clone(), offset=st.offset.clone())
        obs = self.observe(x)
        parts = self.score(x, obs)
        auth = self.authorise(x, obs)
        self.update(x, obs, auth)
        E = ((1 - parts.a_s) * parts.dl2).mean(1)
        self.rec.append(dict(**{k: v.cpu() for k, v in pre.items()}, vlo=obs.vlo.cpu(), vhi=obs.vhi.cpu(), vm=obs.vm.cpu(),
                             **{k: v.cpu() for k, v in self._wit.items()}, follow=auth.follow.cpu(), admit=auth.admit.float().cpu(),
                             R=parts.R.mean(1).cpu(), E=E.cpu(), S=parts.S.mean(1).cpu(), omega=auth.learn[:, 0].cpu(),
                             dep=auth.dep_residual.mean(1).cpu()))
        return parts.S.mean(1), obs, parts, auth


def run_task(ds, ent, bb, variant, seed=0, device=None):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, dev)
    m = XAuth(f, PD.NVAR[ds], dev, test_contiguous=PD.test_continues_train(ds, ent), variant=variant)
    val = m.calibrate(D['val'], D['train'])
    t0 = time.time(); s = []
    for i in range(0, len(D['test']), B):
        s.append(m.step(D['test'][i:i + B].to(dev))[0].cpu())
    per_batch = ('m', 'sd', 'offset', 'vlo', 'vhi', 'vm', 'a', 'kappa', 'a_static', 'follow', 'admit')
    per_win = ('R', 'E', 'S', 'omega', 'dep')
    A = m.anchor
    return dict(test=torch.cat(s).numpy(), val=val, labels=D['test_labels'], variant=variant,
                **{k: torch.stack([r[k] for r in m.rec]) for k in per_batch}, **{k: torch.cat([r[k] for r in m.rec]) for k in per_win},
                p_follow=m.p_follow.cpu(), p_admit=m.p_admit.cpu(), v_lo=A.v_lo.cpu(), v_hi=A.v_hi.cpu(), sd0=A.sd0.cpu(), z=A.z.cpu(),
                lo_b=A.lo_b.cpu(), hi_b=A.hi_b.cpu(), m0=A.m0.cpu(), t_test=time.time() - t0)
