"""AnomalyScorer：异常评分 S_c = R_c + (1 − ã_c) · dl_c²。

  R    冻结骨干在适配坐标下的重构残差（CoordinateAdapter.residual，局部斜率度量，原始单位）
  dl²  窗口水平超出正常带 m ± z·sd 的距离平方（LevelWitness.excess2）
  ã    K1b 评分授权（AmplitudeWitness.scoring_authorisation）：窗口 i 自身 SEG 点片段的局部振幅是否在源域逐点区间（含在线扩展量）内；
       ã = 1 时豁免水平证据
窗口分数 = 通道平均。评分阶段只读状态，不写。
"""
from dataclasses import dataclass

import torch


@dataclass
class ScoreParts:
    S: torch.Tensor      # (B, C) 逐通道分数
    R: torch.Tensor      # (B, C)
    dl2: torch.Tensor    # (B, C)
    a_s: torch.Tensor    # (B, C) 评分授权


class AnomalyScorer:
    def __init__(self, adapter, level):
        self.adapter, self.level = adapter, level

    @torch.no_grad()
    def score(self, x, st, a_s):
        R = self.adapter.residual(x, st)
        dl2 = self.level.excess2(x, st)
        return ScoreParts(S=R + (1 - a_s) * dl2, R=R, dl2=dl2, a_s=a_s)
