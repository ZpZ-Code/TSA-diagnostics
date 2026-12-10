"""B5_16_nca：非传递性交叉授权（Step 14，2026-12-10）。主线 B5_14_arch 源码不改，这里只覆盖 calibrate / authorise / update。

原交叉授权：follow = a = 1[vm ∈ V]，admit = κ = 1[|ℓ − m| ≤ z·sd]；V 的扩展放行跟随、m 的移动放行扩展，可相互确认形成共同漂移。
N2 在动态参照 (m, V) 之外维护独立确认参照 (m*, V*)，初值 = 测试开始时的参照（m* = 验证流结束时的 m，V* = 静态标定区间）：
  h          = 1[mean_i ω_i ≥ 0.5]                本批多数窗口获得源域锚定相依见证的学习授权（0.5 固定）
  a*         = 1[vm ∈ V*]，κ* = 1[|ℓ − m*| ≤ z·sd0]
  follow     = a ∧ (a* ∨ h)，admit = κ ∧ (κ* ∨ h)  （动态参照按它更新）
  仅 h = 1：  follow 的通道 m* ← ℓ；admit 的通道 V* ← V* ∪ {vm}（逐批写入当前批的量，不复制动态参照）
  全部判决用更新前的状态。
N1：follow = a ∧ h，admit = κ ∧ h（同一个 h 作全局门控），不维护确认参照的门控作用。
N0：原版。
N0 / N1 也按 N2 的写入规则维护一份"影子"确认参照（只记录、不参与判决），便于比较。
保持不变：保序流、相依见证、G2 评分公式、sd 更新规则、全部标定。
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch')
from core import data as PD                                  # noqa: E402
from core.backbones import build_backbone, INPUT_WIN         # noqa: E402
from core.config import B                                    # noqa: E402
from core.model import ArchTTA                               # noqa: E402
from core.ops import batch_level                             # noqa: E402

H_MAJ = 0.5


def nca_gate(a, kappa, a_star, kappa_star, h):
    """N2 的授权：follow = a ∧ (a* ∨ h)，admit = κ ∧ (κ* ∨ h)。全部为 bool 张量，h 为标量 bool"""
    return a & (a_star | h), kappa & (kappa_star | h)


def confirm_update(m_star, vs_lo, vs_hi, level, vm, follow, admit, h):
    """确认参照的写入：只在 h 时，把当前批的水平 / 振幅写入被放行的通道；h = False 时原样返回"""
    if not h:
        return m_star, vs_lo, vs_hi
    return (torch.where(follow, level, m_star), torch.where(admit, torch.minimum(vs_lo, vm), vs_lo),
            torch.where(admit, torch.maximum(vs_hi, vm), vs_hi))


class NCA(ArchTTA):
    def __init__(self, *a, variant='N2', force_h=None, **k):
        """force_h：只用于机制单元测试（None = 正常运行；True / False = 每批强制 h）"""
        super().__init__(*a, **k)
        self.variant, self.force_h = variant, force_h
        self.rec = []

    @torch.no_grad()
    def calibrate(self, val, train):
        out = super().calibrate(val, train)
        A, st = self.anchor, self.state
        self.m_star = st.m.clone()
        lo, hi = self.W.amplitude.interval(st)                      # 测试开始时 = 静态标定区间（验证流不扩展）
        self.vs_lo, self.vs_hi = lo.clone(), hi.clone()
        return out

    @torch.no_grad()
    def authorise(self, x, obs):
        auth = super().authorise(x, obs)
        A, st = self.anchor, self.state
        lvl = batch_level(x)
        omega = auth.learn[:, 0]
        h = bool(omega.mean() >= H_MAJ) if self.force_h is None else bool(self.force_h)
        a = auth.follow > 0; kappa = auth.admit
        a_star = (obs.vm >= self.vs_lo) & (obs.vm <= self.vs_hi)
        kappa_star = (lvl - self.m_star).abs() <= A.z * A.sd0
        if self.variant == 'N2':
            follow, admit = nca_gate(a, kappa, a_star, kappa_star, h)
        elif self.variant == 'N1':
            follow, admit = a & h, kappa & h
        else:
            follow, admit = a, kappa
        auth.follow, auth.admit = follow.float(), admit
        self._ctx = dict(level=lvl, h=h, a=a, kappa=kappa, a_star=a_star, kappa_star=kappa_star, follow=follow, admit=admit,
                         m=st.m.clone(), sd=st.sd.clone(), m_star=self.m_star.clone(), vlo=obs.vlo.clone(), vhi=obs.vhi.clone(),
                         vs_lo=self.vs_lo.clone(), vs_hi=self.vs_hi.clone(), vm=obs.vm.clone(), offset=st.offset.clone())
        return auth

    @torch.no_grad()
    def update(self, x, obs, auth):
        c = self._ctx
        super().update(x, obs, auth)
        self.m_star, self.vs_lo, self.vs_hi = confirm_update(self.m_star, self.vs_lo, self.vs_hi, c['level'], obs.vm, c['follow'], c['admit'], c['h'])

    def step(self, x):
        S, obs, parts, auth = super().step(x)
        c = self._ctx
        E = ((1 - parts.a_s) * parts.dl2).mean(1)
        self.rec.append(dict(**{k: (v.cpu() if torch.is_tensor(v) else torch.tensor(v)) for k, v in c.items()},
                             R=parts.R.mean(1).cpu(), E=E.cpu(), S=S.cpu(), omega=auth.learn[:, 0].cpu()))
        return S, obs, parts, auth


def run_task(ds, ent, bb, variant, seed=0, device=None, force_h=None):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, dev)
    m = NCA(f, PD.NVAR[ds], dev, test_contiguous=PD.test_continues_train(ds, ent), variant=variant, force_h=force_h)
    val = m.calibrate(D['val'], D['train'])
    t0 = time.time(); s = []
    for i in range(0, len(D['test']), B):
        s.append(m.step(D['test'][i:i + B].to(dev))[0].cpu())
    per_batch = ('level', 'h', 'a', 'kappa', 'a_star', 'kappa_star', 'follow', 'admit', 'm', 'sd', 'm_star', 'vlo', 'vhi', 'vs_lo', 'vs_hi', 'vm', 'offset')
    A = m.anchor
    return dict(test=torch.cat(s).numpy(), val=val, labels=D['test_labels'], variant=variant,
                **{k: torch.stack([r[k] for r in m.rec]) for k in per_batch}, **{k: torch.cat([r[k] for r in m.rec]) for k in ('R', 'E', 'S', 'omega')},
                v_lo=A.v_lo.cpu(), v_hi=A.v_hi.cpu(), sd0=A.sd0.cpu(), z=A.z.cpu(), t_test=time.time() - t0)
