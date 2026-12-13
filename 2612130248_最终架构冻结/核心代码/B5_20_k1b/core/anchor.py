"""SourceAnchor：源域参照。只由训练段与验证段决定，标定完成后在测试流中只读。

  训练分布      tr_tail（训练段末尾 SEG−1 个点，验证流振幅历史的起点）
  保序流定义域  flow_lo, flow_hi（训练逐点 0.1% / 99.9% 分位）
  CDF 与精度    copula：训练边缘 CDF（逐通道 DEP_NREF 个排序参照点）+ 正态分数上的高斯 copula 精度矩阵 P
  振幅范围      v_lo, v_hi（训练+验证逐批对数振幅均值的 [1−W_Q, W_Q] 分位）：跟随器整批判决 a 的区间（适应用）
                amp_lo, amp_hi（训练+验证逐点局部对数振幅的 [1−W_Q, W_Q] 分位，float64）：K1b 评分授权的源域区间（评分用）
  水平范围      lo_b, hi_b（训练批水平的 0.5% / 99.5% 分位，坐标偏移只作用于范围之外）
  初始尺度      sd0；跟随器起点 m0 = 训练段最后一批的批水平
  校准参数      dep_tau（相依见证学习授权阈值）、z（正常带系数）、auth_train_tail（训练段尾部的振幅判决，验证流第一批的评分授权回退）
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .config import (B, SEG, W_Q, AMP_CAL_STRIDE, MAD_C, LEVEL_RANGE_Q, HW_MIN, SD0_FRAC, FLOW_RANGE_Q, FLOW_NSUB,
                     DEP_NREF, DEP_KEEP_STD, DEP_RIDGE, DEP_Q, DEP_NVAL)
from .ops import quantile_rows, stream_points, segments, log_amplitude, batch_level


class CopulaReference:
    """训练边缘 CDF（秩 → Φ⁻¹ 正态分数）与正态分数上的高斯 copula 精度矩阵（与 B5_8 flow.DependenceWitness 的构造逐行相同）"""

    def __init__(self, tr_pts, device, n_ref=DEP_NREF):
        idx = torch.linspace(0, len(tr_pts) - 1, min(len(tr_pts), n_ref)).long()
        self.ref = tr_pts[idx].to(device).sort(0).values.T.contiguous()          # (C, n)
        g = self.gauss(tr_pts[idx].to(device))
        self.keep = g.std(0) > DEP_KEEP_STD
        G = g[:, self.keep]
        S = torch.cov(G.T) + DEP_RIDGE * torch.eye(G.shape[1], device=device)
        self.P = torch.linalg.inv(S)
        self.d = torch.sqrt(torch.diag(self.P))

    def gauss(self, x):
        """x (N, C) → 训练边缘分布下的正态分数 g_s"""
        n = self.ref.shape[1]
        xt = x.T.contiguous()
        lo = torch.searchsorted(self.ref, xt, right=False); hi = torch.searchsorted(self.ref, xt, right=True)
        u = ((lo + hi).float() / 2 + 1) / (n + 2)
        return (torch.special.ndtri(u)).T


@dataclass
class SourceAnchor:
    tr_tail: torch.Tensor
    flow_lo: torch.Tensor
    flow_hi: torch.Tensor
    copula: CopulaReference
    dep_tau: torch.Tensor
    v_lo: torch.Tensor
    v_hi: torch.Tensor
    amp_lo: torch.Tensor
    amp_hi: torch.Tensor
    lo_b: torch.Tensor
    hi_b: torch.Tensor
    sd0: torch.Tensor
    m0: torch.Tensor
    auth_train_tail: torch.Tensor
    z: Optional[torch.Tensor] = None                 # 需要在线机制走一遍验证流才能得到，见 model.calibrate
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def fit_static(train, val, device, residual_fn):
    """源域参照中不依赖在线机制的部分。residual_fn(copula, windows) → 相依见证的窗口残差 (N, C)（见证空间的公式只在 witness.py 定义一次）"""
    tr_pts = stream_points(train).float()
    sub = tr_pts[torch.linspace(0, len(tr_pts) - 1, min(len(tr_pts), FLOW_NSUB)).long()]
    flow_lo, flow_hi = torch.quantile(sub, FLOW_RANGE_Q[0], 0).to(device), torch.quantile(sub, FLOW_RANGE_Q[1], 0).to(device)
    cop = CopulaReference(tr_pts, device)
    vv = val[torch.linspace(0, len(val) - 1, min(len(val), DEP_NVAL)).long()].to(device)
    dep_tau = torch.quantile(residual_fn(cop, vv).mean(1), DEP_Q)
    # 振幅区间：训练+验证上逐批（B 窗，步长 AMP_CAL_STRIDE）对数振幅均值的分位
    tr_d, va_pts = tr_pts.to(device), stream_points(val).float().to(device)
    vt = log_amplitude(segments(tr_d, torch.arange(SEG - 1, len(tr_d), device=device)))
    vv = log_amplitude(segments(va_pts, torch.arange(SEG - 1, len(va_pts), device=device)))
    bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), AMP_CAL_STRIDE)])
    Dv = torch.cat([bm(vt), bm(vv)])
    v_lo, v_hi = quantile_rows(Dv, 1 - W_Q), quantile_rows(Dv, W_Q)
    # K1b 评分授权的源域区间：同一批逐点局部对数振幅（每个片段一个观测，不取批均值）的同一分位；numpy float64 线性插值
    loc = torch.cat([vt, vv]).double().cpu().numpy()
    amp_lo = torch.from_numpy(np.quantile(loc, 1 - W_Q, axis=0)).to(device)
    amp_hi = torch.from_numpy(np.quantile(loc, W_Q, axis=0)).to(device)
    # 水平：训练段批水平的熟悉范围、噪声尺度，起点 = 训练段末尾
    L = torch.stack([batch_level(train[i:i + B].to(device)) for i in range(0, len(train) - B + 1, B)])
    lo_b, hi_b = torch.quantile(L, LEVEL_RANGE_Q[0], 0), torch.quantile(L, LEVEL_RANGE_Q[1], 0)
    hw = ((hi_b - lo_b) / 2).clamp_min(HW_MIN)
    sd0 = torch.maximum(MAD_C * (L[1:] - L[:-1]).abs().median(0).values, SD0_FRAC * hw)
    # 训练段最后 B 个点结尾的片段的振幅判决（训练段与验证段连续，属于合法历史）
    ends = torch.arange(len(tr_d) - B, len(tr_d), device=device)
    vm = log_amplitude(segments(tr_d, ends)).mean(0)
    auth_tt = ((vm >= v_lo) & (vm <= v_hi)).float()
    return SourceAnchor(tr_tail=tr_pts[-(SEG - 1):], flow_lo=flow_lo, flow_hi=flow_hi, copula=cop, dep_tau=dep_tau,
                        v_lo=v_lo, v_hi=v_hi, amp_lo=amp_lo, amp_hi=amp_hi, lo_b=lo_b, hi_b=hi_b, sd0=sd0, m0=L[-1], auth_train_tail=auth_tt)
