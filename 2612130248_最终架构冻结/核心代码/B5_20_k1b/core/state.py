"""OnlineState：在线状态。测试流中只有 update 阶段写它；observe / score / authorise 只读。

  跟随器      follower.m（正常水平）、follower.sd（正常带尺度）、follower.prev（上一批水平）、follower.inn（最近 SK 个批水平增量）
  振幅区间    vadm_lo, vadm_hi（交叉授权扩展出的动态部分；None = 尚未扩展）
  历史缓冲    hist（最近 SEG−1 个真实逐点）、lead（本段流的第一批尚未到达）
  坐标适配    offset（跟随器水平超出训练熟悉范围的部分）、flow（保序流参数 θ、β）、opt（Adam 状态）
  评分授权    prev_auth（上一批的振幅整批判决，K1b 在没有完整片段的窗口上的回退）
"""
from dataclasses import dataclass, field
from typing import Optional

import torch

from .config import SEG, SK, SK_MIN, MAD_C


class Follower:
    """正常水平 m 与正常带尺度 sd（与 B5_8 method.Follower 逐行相同）"""

    def __init__(self, m0, sd0):
        self.m, self.sd0 = m0.clone(), sd0
        self.inn, self.prev, self.sd = [], None, sd0

    def update(self, level, a):
        self.m = torch.where(a > 0, level, self.m)
        if self.prev is not None:
            self.inn = (self.inn + [(level - self.prev).abs()])[-SK:]
        self.prev = level.clone()
        if len(self.inn) >= SK_MIN:
            self.sd = torch.maximum(self.sd0, MAD_C * torch.stack(self.inn).median(0).values)


@dataclass
class OnlineState:
    follower: Follower
    flow: torch.nn.Module
    opt: torch.optim.Optimizer
    offset: torch.Tensor
    hist: torch.Tensor
    lead: bool = True
    vadm_lo: Optional[torch.Tensor] = None
    vadm_hi: Optional[torch.Tensor] = None
    prev_auth: Optional[torch.Tensor] = None
    t: int = 0
    log: dict = field(default_factory=lambda: dict(a_mean=[], offset_ch=[], learn_frac=[]))

    # 便捷只读视图
    @property
    def m(self):
        return self.follower.m

    @property
    def sd(self):
        return self.follower.sd

    def begin_stream(self, prev, n_var, device):
        """一段流开始：prev = 这段流之前真实存在且连续的点（逐点序列），没有则为 None（历史从空开始）。
        第一批到来时再补上第一个窗口自身在末点之前的 WIN−1 个点（见 witness.AmplitudeWitness.observe）。"""
        self.hist = (prev[-(SEG - 1):] if prev is not None else torch.zeros(0, n_var)).to(device)
        self.lead = True
