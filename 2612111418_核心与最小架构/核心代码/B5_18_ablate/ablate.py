"""B5_18_ablate：Step 16 完整验收的核心机制对照（只去掉或替换已有机制，不新增模块；主线 B5_14_arch 源码不改）。

交叉授权（2×2 中缺的三格，F1A2 = B5_14 本身；实现复用 B5_15_xauth.XAuth）
  F1A3  跟随由振幅见证授权，振幅区间无条件扩展
  F2A2  跟随无条件，振幅区间由水平见证授权扩展
  F2A3  两侧都无条件
原始空间的源域锚定见证
  W1    相依见证读适配后的坐标 T(x) = M(x − o)（打分时的状态），其余不变；对照"见证只读原始数据"
冻结骨干下的保序坐标适配
  P1    保序流不学习（M 恒等），offset 照常
  P2    不做坐标适配：M 恒等且 offset ≡ 0（跟随器仍提供水平证据的参照与 G2）
"""
import os, sys
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch')
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_15_xauth')
from core.model import ArchTTA                               # noqa: E402
from core.witness import dependence_residual                 # noqa: E402
import xauth as XA                                           # noqa: E402

VARIANTS = ('F1A3', 'F2A2', 'F2A3', 'W1', 'P1', 'P2')


class AdaptedWitness(ArchTTA):
    """W1：相依见证读 T(x)"""

    @torch.no_grad()
    def authorise(self, x, obs):
        auth = super().authorise(x, obs)
        st = self.state
        y = self.adapter.forward(x, st)[0]
        cr = dependence_residual(self.anchor.copula, y)
        auth.dep_residual = cr
        auth.learn = (cr.mean(1, keepdim=True) <= self.anchor.dep_tau).float().expand(-1, cr.shape[1])
        return auth


def _no_learn(self, x, wgt, st):
    return None


def _zero_offset(self, st):
    st.offset = torch.zeros_like(st.m)


def build(variant, f, n_var, dev, test_contiguous):
    if variant in ('F1A3', 'F2A2', 'F2A3'):
        return XA.XAuth(f, n_var, dev, test_contiguous=test_contiguous, variant=variant)
    # P1 / P2 在类上替换（每个进程只跑一个变体），使验证流（阈值来源）与测试流按同一设置运行
    import core.adapter as CA
    if variant in ('P1', 'P2'):
        CA.CoordinateAdapter.learn = _no_learn
    if variant == 'P2':
        CA.CoordinateAdapter.sync_offset = _zero_offset
    cls = AdaptedWitness if variant == 'W1' else ArchTTA
    return cls(f, n_var, dev, test_contiguous=test_contiguous)
