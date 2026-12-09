"""形状见证网络（动态视角）。

每个长 SEG 的片段逐通道减去最小二乘直线（去掉水平与趋势），再除以残差标准差：
    形状 S = r / sd(r)，    对数振幅 v = log max(sd(r), S_MIN)
网络只看所有通道的形状 S（轴向注意力：时间方向 + 通道方向），自监督训练两个任务：
(a) 掩码形状块重构；(b) 由形状预测每个通道的对数振幅（高斯均值与对数方差）。
水平和振幅本身都不是输入，所以跟随器移动水平不会改变见证的判断。
每个实体在自己的训练段上训练，不用标签，不用合成数据。
"""
import numpy as np
import torch
import torch.nn as nn

SEG, PATCH = 64, 8
S_MIN = 0.01


def split(X):
    """X (N, SEG, C) -> 形状 S (N, SEG, C)，对数振幅 v (N, C)"""
    t = torch.linspace(-1, 1, X.shape[1], device=X.device)[None, :, None]
    mu = X.mean(1, keepdim=True)
    slope = ((X - mu) * t).sum(1, keepdim=True) / (t ** 2).sum()
    r = X - mu - slope * t
    sd = r.std(1, keepdim=True)
    v = torch.log(sd.clamp_min(S_MIN)).squeeze(1)
    S = r / sd.clamp_min(S_MIN)
    return S, v


class AxialBlock(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.t = nn.MultiheadAttention(d, h, batch_first=True)
        self.c = nn.MultiheadAttention(d, h, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, z):                       # z (B, C, P, d)
        B, C, P, d = z.shape
        a = self.n1(z).reshape(B * C, P, d)
        z = z + self.t(a, a, a, need_weights=False)[0].reshape(B, C, P, d)
        a = self.n2(z).transpose(1, 2).reshape(B * P, C, d)
        z = z + self.c(a, a, a, need_weights=False)[0].reshape(B, P, C, d).transpose(1, 2)
        return z + self.ff(self.n3(z))


class Witness(nn.Module):
    def __init__(self, n_var, d=64, layers=2):
        super().__init__()
        self.P = SEG // PATCH
        self.emb = nn.Linear(PATCH, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        self.ch = nn.Parameter(0.02 * torch.randn(n_var, d))
        self.pos = nn.Parameter(0.02 * torch.randn(self.P, d))
        self.blocks = nn.ModuleList([AxialBlock(d) for _ in range(layers)])
        self.rec = nn.Linear(d, PATCH)
        self.vol = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def forward(self, S, mask):
        """S (B, SEG, C)；mask (B, C, P)，True = 遮住 -> 重构 (B, C, P, PATCH)，振幅预测 (均值, 对数方差) (B, C)"""
        B, _, C = S.shape
        tok = S.permute(0, 2, 1).reshape(B, C, self.P, PATCH)
        z = self.emb(tok)
        z = torch.where(mask[..., None], self.mask_tok.expand_as(z), z) + self.ch[None, :, None] + self.pos[None, None]
        for b in self.blocks:
            z = b(z)
        r = self.vol(z.mean(2))
        return self.rec(z), r[..., 0], r[..., 1].clamp(-8, 4)


def train_witness(series, n_var, steps=3000, bs=128, lr=1e-3, p_mask=0.3, device='cuda', seed=0, log=None):
    """series: 训练段 (T, C) numpy 数组"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Witness(n_var).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = len(series)
    ser = torch.tensor(series, dtype=torch.float32, device=device)
    P = SEG // PATCH
    for it in range(steps):
        ends = rng.integers(SEG - 1, T, bs)
        idx = torch.as_tensor(ends[:, None] - np.arange(SEG - 1, -1, -1)[None], device=device)
        S, v = split(ser[idx])
        mask = torch.rand(bs, n_var, P, device=device) < p_mask
        rec, _, _ = net(S, mask)
        _, m, lv = net(S, torch.zeros_like(mask))
        tgt = S.permute(0, 2, 1).reshape(bs, n_var, P, PATCH)
        l_rec = (((rec - tgt) ** 2).mean(-1) * mask).sum() / mask.sum().clamp_min(1)
        l_vol = (0.5 * (lv + (v - m) ** 2 / lv.exp())).mean()
        loss = l_rec + l_vol
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if log and (it % 500 == 0 or it == steps - 1):
            log(f'step {it} rec {l_rec.item():.4f} vol {l_vol.item():.4f}')
    return net.eval()


@torch.no_grad()
def embed(net, X, chunk=1024):
    """X (N, SEG, C) -> 逐 (片段, 通道) 的形状表示 (N, C, d) 与对数振幅 (N, C)"""
    E, V = [], []
    P = SEG // PATCH
    for i in range(0, len(X), chunk):
        S, v = split(X[i:i + chunk]); Bn, _, C = S.shape
        z = net.emb(S.permute(0, 2, 1).reshape(Bn, C, P, PATCH)) + net.ch[None, :, None] + net.pos[None, None]
        for b in net.blocks:
            z = b(z)
        E.append(z.mean(2)); V.append(v)
    return torch.cat(E), torch.cat(V)


@torch.no_grad()
def knn_dist(Fq, Fr, k=10, tq=None, tr=None, chunk=8192):
    """逐通道到参照中 k 个最近表示的平均距离；tq/tr 为片段结束时刻（可选）：
    与查询在时间上重叠的参照被忽略（训练段样本内标定用）"""
    out = torch.empty(Fq.shape[0], Fq.shape[1], device=Fq.device)
    for c in range(Fq.shape[1]):
        for i in range(0, len(Fq), chunk):
            d = torch.cdist(Fq[i:i + chunk, c], Fr[:, c])
            if tq is not None:
                d = d + 1e6 * ((tq[i:i + chunk, None] - tr[None]).abs() < SEG)
            out[i:i + chunk, c] = d.topk(k, largest=False).values.mean(1)
    return out
