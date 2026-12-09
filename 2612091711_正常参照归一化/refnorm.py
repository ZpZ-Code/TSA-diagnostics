"""正常参照归一化（Step 6，诊断/2612091711_正常参照归一化/）：方法源码、在线反事实前向、水平平移探针、单元测试。

一、源码核查（TSLib 4e938a17，models/PatchTST.py:151、models/iTransformer.py:88，两者 anomaly_detection 的归一化段逐字相同）
    means = x_enc.mean(1, keepdim=True).detach()                       # 窗口均值 μ_w（逐窗口、逐通道，100 点）
    x_enc = x_enc - means
    stdev = sqrt(var(x_enc, dim=1, unbiased=False) + 1e-5)              # 窗口标准差 σ_w（方差平移不变）
    x_enc /= stdev                                                       # z = (x − μ_w) / σ_w
    ... 编码、解码 g(z) ...
    dec_out = dec_out * stdev + means                                    # x̂ = σ_w · g(z) + μ_w
  重构误差 x − x̂ = σ_w · (z − g(z))。对整窗加常数 δ：μ_w → μ_w + δ，σ_w、z 不变，误差严格不变；
  对整窗做任意仿射变换 a·x + b（a > 0）也只把误差整体乘 a²。因此在骨干外部减去任何参照（B5_8 的 offset、外部减均值）
  都会被内部归一化重新抵消 —— 这就是 Step 5 中 PatchTST / iTransformer 上 R1 ≡ R0 的原因。
  要让骨干看见"相对参照的水平"，只能替换内部的 means 这一行：必须侵入骨干源码。

二、接口（install_reference_norm）
  把 anomaly_detection 源码中唯一的一行 `means = x_enc.mean(1, keepdim=True).detach()` 换成
  `means = self._norm_ref(x_enc).detach()`，其余逐字不变（含 tslib_bb 的 `x_enc /= stdev` → `x_enc = x_enc / stdev`）：
    core.norm_ref = None        → μ_w（N0，与原模型逐位相同，单元测试 1）
    core.norm_ref = μ_ref       → (C,) 或 (B, C)：归一化与反归一化用同一个 μ_ref；σ_w 仍由 var(x − μ_ref) = var(x) 得到，
                                   与原来的窗口标准差、eps 完全相同。z = (x − μ_ref) / σ_w，x̂ = σ_w · g(z) + μ_ref。
  骨干权重、结构、输入窗都不变，不重新训练。

三、实验组（同一次 B5_8 在线运行中，每批评分前的只读前向；不用保序流、不用 offset、不加水平证据）
  N0：原始窗口归一化 = Step 5 的 R0
  N1：μ_ref = 训练段逐通道均值（数据按训练段 StandardScaler 标准化，故 μ_ref ≈ 0；显式计算，不假设）
  N2：μ_ref = 本批评分前 B5_8 跟随器的正常水平 F.m（B5_8 原有跟随器与授权，在线更新不变）
  另记录 R2（B5_8 完整骨干路径）与 G2 水平证据 E 的分量，供 R2+E 参照（与 Step 5 相同）。
"""
import os, sys, textwrap, types
from contextlib import contextmanager
import numpy as np
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/诊断/2612091358_评分授权解耦')
import decouple as DC   # noqa: E402

TSL = '/data/datasets/zpz/warehouse/TSA/baselines/Time-Series-Library/models'
FILES = {'PATCHTST': f'{TSL}/PatchTST.py', 'ITRANSFORMER': f'{TSL}/iTransformer.py'}
OLD = 'means = x_enc.mean(1, keepdim=True).detach()'
NEW = 'means = self._norm_ref(x_enc).detach()'
CHUNK = 256
SHIFTS = (-4.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0)   # 探针平移量，训练段标准差单位（数据已按训练段标准化）
N_PROBE = 256


# ============================== 一、归一化接口 ==============================
def _norm_ref(self, x_enc):
    r = self.norm_ref
    if r is None:
        return x_enc.mean(1, keepdim=True)
    r = r.to(x_enc.dtype)
    return (r[None, None] if r.dim() == 1 else r[:, None]).expand(x_enc.shape[0], 1, x_enc.shape[2])


def install_reference_norm(core, bb):
    """core：TSLib 的 PatchTST / iTransformer Model。只替换 anomaly_detection 中计算 means 的一行。"""
    src = open(FILES[bb]).read()
    i = src.index('    def anomaly_detection(self, x_enc):')
    j = src.index('\n    def ', i + 10)
    body = textwrap.dedent(src[i:j])
    assert body.count(OLD) == 1 and body.count('x_enc /= stdev') == 1
    body = body.replace(OLD, NEW).replace('x_enc /= stdev', 'x_enc = x_enc / stdev')
    g = dict(type(core).anomaly_detection.__globals__)
    exec(compile(body, FILES[bb], 'exec'), g)
    core.anomaly_detection = types.MethodType(g['anomaly_detection'], core)
    core._norm_ref = types.MethodType(_norm_ref, core)
    core.norm_ref = None
    return core


@contextmanager
def reference(f, ref):
    """f：B5_8 的骨干包装（f.core 为 TSLib 模型）。在 with 块内用 μ_ref 归一化，退出后恢复窗口均值。"""
    f.core.norm_ref = ref
    try:
        yield
    finally:
        f.core.norm_ref = None


def recon_err(f, xin, tail, ref=None):
    """(N, L, C) → (N, C)：原始单位的平方重构误差，取最后 tail 个位置平均（与 B5_8 相同的时间范围）"""
    out = []
    with reference(f, ref):
        for i in range(0, xin.shape[0], CHUNK):
            y = xin[i:i + CHUNK]
            rr = None if ref is None or ref.dim() == 1 else ref[i:i + CHUNK]
            if rr is not None:
                f.core.norm_ref = rr
            e = (f(y) - y) ** 2
            out.append(e[:, -tail:].mean(1))
    return torch.cat(out)


# ============================== 三、在线反事实前向 ==============================
class RefNorm(DC.Scored):
    """B5_8 在线运行原样（mode=2 只决定记录中的 E 用 G2 评分授权，与 Step 5 相同）；每批评分前加三次只读前向 N0 / N1 / N2"""

    def calibrate(self, val, train, log=print):
        tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
        self.mu_tr = tr_pts.double().mean(0).float().to(self.device)          # N1 参照：训练段逐通道均值
        return super().calibrate(val, train, log=log)

    @torch.no_grad()
    def _evidence(self, x, w):
        st = (self.offset.clone(), self.flow.theta.detach().clone(), self.flow.beta.detach().clone(), self.F.m.clone())
        m_now = self.F.m.clone()
        n0 = recon_err(self.f, x, self.tail)                                   # N0 = R0
        n1 = recon_err(self.f, x, self.tail, self.mu_tr)                       # N1
        n2 = recon_err(self.f, x, self.tail, m_now)                            # N2
        assert self.f.core.norm_ref is None
        assert torch.equal(st[0], self.offset) and torch.equal(st[1], self.flow.theta) and torch.equal(st[2], self.flow.beta) and torch.equal(st[3], self.F.m)
        out = super()._evidence(x, w)                                          # B5_8 原样：R2 = 记录中的 r
        mw = x.mean(1)                                                         # 骨干实际使用的 100 点窗口均值
        sw = torch.sqrt(x.var(1, unbiased=False) + 1e-5)                       # 骨干实际使用的窗口标准差
        self.rec[self.phase][-1].update(n0=n0.cpu(), n1=n1.cpu(), n2=n2.cpu(), m=m_now.cpu(),
                                         u1=((mw - self.mu_tr) / sw).cpu(), u2=((mw - m_now) / sw).cpu())
        return out


# ============================== 探针：纯水平平移 ==============================
@torch.no_grad()
def probe(f, X, tail, refs):
    """X：(N, L, C) 正常窗口。对整窗加 δ（训练段标准差单位），参照保持不变。
    all：所有通道同时平移；one：每次只平移一个通道，只记录被平移通道的误差（iTransformer 跨通道注意力，两者可能不同）。
    返回 {组: {'all': (S, C) 窗口平均误差, 'all_med': 中位数, 'one': (S, C), 'one_med': (S, C)}}"""
    S, C = len(SHIFTS), X.shape[2]
    out = {}
    for k, ref in refs.items():
        a, am, o, om = (torch.zeros(S, C) for _ in range(4))
        for si, d in enumerate(SHIFTS):
            e = recon_err(f, X + d, tail, ref)
            a[si], am[si] = e.mean(0).cpu(), e.median(0).values.cpu()
            for c in range(C):
                Xc = X.clone(); Xc[:, :, c] += d
                ec = recon_err(f, Xc, tail, ref)[:, c]
                o[si, c], om[si, c] = ec.mean().cpu(), ec.median().cpu()
        out[k] = dict(all=a, all_med=am, one=o, one_med=om)
    return out


# ============================== 单元测试 ==============================
@torch.no_grad()
def selftest(f, X, tail):
    import copy
    core = f.core
    orig = copy.deepcopy(core)                                                 # 未安装接口的原模型
    orig.anomaly_detection = type(core).anomaly_detection.__get__(orig)
    res = {}
    y0 = orig(X, None, None, None); y1 = core(X, None, None, None)
    res['1_接口默认与原模型逐位相同'] = bool(torch.equal(y0, y1))
    yw = recon_err(f, X, tail, X.mean(1))                                      # 显式传入逐窗口均值 (B, C)
    res['2_显式窗口均值与N0最大相对差'] = float(((yw - recon_err(f, X, tail)).abs() / (recon_err(f, X, tail).abs() + 1e-8)).max())
    e0, e0d = recon_err(f, X, tail), recon_err(f, X + 3.0, tail)
    res['3_N0对整窗平移3的误差最大相对变化'] = float(((e0d - e0).abs() / (e0.abs() + 1e-8)).max())
    ref = torch.randn(X.shape[2], device=X.device)
    with reference(f, ref):
        ya = f(X)
    with reference(f, ref + 3.0):
        yb = f(X + 3.0)
    res['4_同移输入与参照则输出同移_最大绝对差'] = float((yb - 3.0 - ya).abs().max())
    with reference(f, ref):
        ya2 = f(X)
    res['5_同参照两次前向逐位相同'] = bool(torch.equal(ya, ya2))
    e1, e1d = recon_err(f, X, tail, ref), recon_err(f, X + 3.0, tail, ref)
    res['6_N1对整窗平移3的误差中位相对变化'] = float(((e1d - e1).abs() / (e1.abs() + 1e-8)).median())
    return res


# ============================== 主流程（每任务一次） ==============================
def run_task(ds, ent, bb, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    R = DC.R
    D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
    f = R.build_backbone(bb, ds, ent, seed, R.PD.NVAR[ds], R.PD.WIN, dev)
    install_reference_norm(f.core, bb)
    m = RefNorm(f, R.PD.NVAR[ds], dev, seed, key=f'{ds}_{ent}', test_contiguous=R.PD.test_continues_train(ds, ent), mode=2)
    val = m.calibrate(D['val'], D['train'], log=lambda *_: None)
    # 探针：验证段最后 N_PROBE 个窗口（正常、紧接测试流之前）；N2 参照 = 测试流开始前的跟随器水平
    Xp = D['val'][-N_PROBE:].to(dev)
    tests = selftest(f, Xp[:64], m.tail)
    pr = probe(f, Xp, m.tail, {'N0': None, 'N1': m.mu_tr, 'N2': m.F.m.clone()})
    pr_u = dict(u1=((Xp.mean(1) - m.mu_tr) / torch.sqrt(Xp.var(1, unbiased=False) + 1e-5)).cpu(),
                u2=((Xp.mean(1) - m.F.m) / torch.sqrt(Xp.var(1, unbiased=False) + 1e-5)).cpu())
    s = []
    for i in range(0, len(D['test']), R.B):
        x = D['test'][i:i + R.B].to(dev)
        s.append(m.score(x).cpu()); m.adapt(x)
    return torch.cat(s).numpy(), val, D['test_labels'], m, tests, pr, pr_u


if __name__ == '__main__':
    ds, ent, bb = sys.argv[1:4]
    OUT = '/data/datasets/zpz/warehouse/TSA/results/refnorm_2612091711/raw'
    s, val, labels, m, tests, pr, pr_u = run_task(ds, ent, bb)
    os.makedirs(OUT, exist_ok=True)
    keep = ('n0', 'n1', 'n2', 'm', 'u1', 'u2', 'r', 'dl2', 'a', 'amps', 'n_excl', 'vlo', 'vhi', 'prev')
    rec = {ph: [{k: b[k] for k in keep} for b in m.rec[ph]] for ph in ('val', 'test')}
    torch.save(dict(test=s, val=val, labels=labels, rec=rec, tests=tests, probe=pr, probe_u=pr_u, shifts=SHIFTS,
                    mu_tr=m.mu_tr.cpu()), f'{OUT}/{ds}_{ent}_{bb}.pt.tmp')
    os.replace(f'{OUT}/{ds}_{ent}_{bb}.pt.tmp', f'{OUT}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, 'batches', m.t, tests, flush=True)
