"""基本统计运算（与 B5_8 bcore/method.py 中同名函数逐行相同）。"""
import torch

from .config import SEG, S_MIN, N_BLOCKS, QUANTILE_MAX


def quantile_rows(x, q):
    """沿第 0 维取分位；超过 torch 尺寸上限时等距抽行"""
    if x.numel() > QUANTILE_MAX:
        x = x[torch.linspace(0, len(x) - 1, QUANTILE_MAX // x.shape[1]).long()]
    return torch.quantile(x, q, 0)


def stream_points(w):
    """步长 1 的连续窗口 (N, L, C) → 逐点序列 (N + L − 1, C)"""
    return torch.cat([w[0, :-1], w[:, -1]])


def segments(pts, ends):
    """逐点序列 pts (T, C)，片段末点下标 ends (n,) → (n, SEG, C)，每段以 ends 结尾（因果）"""
    return pts[ends[:, None] - torch.arange(SEG - 1, -1, -1, device=pts.device)[None]]


def log_amplitude(X, chunk=1024):
    """X (N, SEG, C) → 逐通道去掉最小二乘直线后的残差标准差的对数 (N, C)"""
    out = []
    for i in range(0, len(X), chunk):
        Xi = X[i:i + chunk]
        t = torch.linspace(-1, 1, Xi.shape[1], device=Xi.device)[None, :, None]
        mu = Xi.mean(1, keepdim=True)
        slope = ((Xi - mu) * t).sum(1, keepdim=True) / (t ** 2).sum()
        out.append(torch.log((Xi - mu - slope * t).std(1, keepdim=True).clamp_min(S_MIN)).squeeze(1))
    return torch.cat(out)


def window_level(x, tail=0):
    """窗口水平：(B, L, C) → (B, C)，有效时间范围的均值（tail = 骨干的有效尾长，0 表示整窗）"""
    return (x[:, -tail:] if tail else x).mean(1)


def batch_level(x, n_blocks=N_BLOCKS):
    """批的稳健水平：分块取逐通道中位数，再对各块取中位数。(C,)"""
    blocks = torch.tensor_split(torch.arange(x.shape[0], device=x.device), min(n_blocks, x.shape[0]))
    return torch.stack([x[i].reshape(-1, x.shape[-1]).median(0).values for i in blocks]).median(0).values
