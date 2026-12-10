"""B5_17_condwit：可学习的跨视角条件见证（Step 15，2026-12-10）。主线 B5_14_arch 源码不改。

问题：振幅见证放行（a = 1）不代表水平变化正常。条件见证用"其余通道的水平变化 + 其余通道的振幅"预测目标通道的水平变化，
预测得了 → 该水平变化与跨通道的正常工况一致（条件支持）；预测不了 → 只有振幅见证一个视角支持。

  d_{i,c} = (窗口水平_{i,c} − m_c) / sd0_c          m 为打分时（更新前）的跟随器水平
  d̂_{i,c} = f_θ(d_{i,−c}, u_{i,−c})                  u：以窗口末点结尾的 64 点片段的去趋势对数振幅（因果），按训练段逐通道标准化
  e_{i,c} = |d_{i,c} − d̂_{i,c}|
  屏蔽：目标通道的 d 与 u 都不进入它自己的预测（目标通道的去趋势振幅会对自身水平台阶起反应，等于泄露目标的幅度）。
  f_θ：逐通道的线性部分 + 残差 MLP（2 层隐层 32，ReLU）；线性部分用闭式岭回归初始化，MLP 末层零初始化 → 起点 = 线性模型。
  线性对照：同样的输入与屏蔽，逐通道闭式岭回归。

源域：训练段 → 验证段按真实时间顺序推进原版状态（a 授权跟随、κ 授权扩展、历史缓冲连续），逐窗口得到 (d, u)；
  训练段训练，验证段（时间上在后、独立）作留出：评价预测能力并标定
  τ_window[c] = 验证窗口 e 的 99% 分位，τ_batch[c] = 验证段 256 窗批（步长 64）上 median_i e 的 99% 分位。
测试：预测网络冻结；不用测试标签、不用合成异常。

在线（C0 = B5_14；条件见证在 C0 中只记录、不参与）：
  p_i = 1[e_i ≤ τ_window]，p_b = 1[median_i e_i ≤ τ_batch]
  C1：follow = a ∧ (κ ∨ p_b)
  C2：C1 + G2 评分豁免 ã_new = ã ∧ (窗口水平在正常带内 ∨ p_i)
  C3：C2，f_θ 换成线性对照
振幅区间扩展（κ）、水平证据公式、保序流、相依见证不变；条件误差不直接进入异常分数。
"""
import math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch')
from core import data as PD                                  # noqa: E402
from core.backbones import build_backbone, INPUT_WIN         # noqa: E402
from core.config import B, SEG                               # noqa: E402
from core.model import ArchTTA                               # noqa: E402
from core.ops import batch_level, window_level               # noqa: E402
from core.state import Follower, OnlineState                 # noqa: E402

PRED = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_17_condwit/pred'
HID, STEPS, BATCH, LR, RIDGE, Q, CAL_STRIDE = 32, 3000, 2048, 1e-3, 1e-4, 0.99, 64
REP_BACKBONE = {10: 'MLP', 100: 'PATCHTST'}                   # 源域状态只依赖窗口长度（批水平读整窗），每个长度用一个骨干完成标定


# ---------------- 条件预测器 ----------------
def target_mask(C, device):
    M = torch.ones(C, 2 * C, device=device)
    idx = torch.arange(C, device=device)
    M[idx, idx] = 0; M[idx, C + idx] = 0
    return M


class CondPredictor(nn.Module):
    def __init__(self, C, nonlinear=True):
        super().__init__()
        self.C, self.nonlinear = C, nonlinear
        self.register_buffer('M', target_mask(C, 'cpu'))
        self.register_buffer('inv_d', torch.ones(C))                                 # 输入侧 d 的逐通道标准化（训练段标准差的倒数）；目标仍为 sd0 单位的 d
        self.lin_w = nn.Parameter(torch.zeros(C, 2 * C)); self.lin_b = nn.Parameter(torch.zeros(C))
        if nonlinear:
            g = torch.Generator().manual_seed(0)
            self.W1 = nn.Parameter(torch.randn(C, 2 * C, HID, generator=g) * math.sqrt(2 / (2 * C))); self.b1 = nn.Parameter(torch.zeros(C, HID))
            self.W2 = nn.Parameter(torch.randn(C, HID, HID, generator=g) * math.sqrt(2 / HID)); self.b2 = nn.Parameter(torch.zeros(C, HID))
            self.W3 = nn.Parameter(torch.zeros(C, HID)); self.b3 = nn.Parameter(torch.zeros(C))

    def forward(self, d, u):
        X = torch.cat([d * self.inv_d, u], 1)[:, None, :] * self.M[None]          # (N, C, 2C)：目标通道的 d、u 被屏蔽
        out = torch.einsum('nck,ck->nc', X, self.lin_w) + self.lin_b
        if self.nonlinear:
            h = torch.relu(torch.einsum('nck,ckh->nch', X, self.W1) + self.b1)
            h = torch.relu(torch.einsum('nch,chg->ncg', h, self.W2) + self.b2)
            out = out + torch.einsum('nch,ch->nc', h, self.W3) + self.b3
        return out


@torch.no_grad()
def apply(pred, d, u, chunk=4096):
    return torch.cat([pred(d[i:i + chunk], u[i:i + chunk]) for i in range(0, len(d), chunk)])


@torch.no_grad()
def ridge_fit(pred, d, u):
    """逐通道闭式岭回归（float64），写入 pred 的线性部分"""
    C = d.shape[1]
    X = torch.cat([d * pred.inv_d, u], 1).double(); N = X.shape[0]
    for c in range(C):
        k = pred.M[c].bool()
        Xc = torch.cat([X[:, k], torch.ones(N, 1, dtype=X.dtype, device=X.device)], 1)
        G = Xc.T @ Xc + RIDGE * N * torch.eye(Xc.shape[1], dtype=X.dtype, device=X.device)
        w = torch.linalg.solve(G, Xc.T @ d[:, c].double())
        pred.lin_w[c].zero_(); pred.lin_w[c, k] = w[:-1].float(); pred.lin_b[c] = w[-1].float()


def train_nn(pred, d, u):
    g = torch.Generator(device=d.device).manual_seed(0)
    opt = torch.optim.Adam(pred.parameters(), lr=LR)
    N = d.shape[0]; losses = []
    for s in range(STEPS):
        idx = torch.randint(0, N, (min(BATCH, N),), generator=g, device=d.device)
        loss = ((pred(d[idx], u[idx]) - d[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 0 or s == STEPS - 1:
            losses.append(float(loss))
    return losses


# ---------------- 源域状态序列 ----------------
@torch.no_grad()
def source_sequence(model, train, val):
    """真实时间顺序：训练段（历史从空开始）→ 验证段（历史接训练段末尾，跟随器与区间连续）；原版规则推进状态。
    → 逐窗口 d (N, C)、u_raw (N, C)（无完整历史的窗口为 nan）、段标记、批号，以及逐批 a、κ、批水平相对 m 的偏离"""
    A, Wt, dev, tail = model.anchor, model.W, model.device, model.tail
    st = OnlineState(follower=Follower(batch_level(train[:B].to(dev)), A.sd0), flow=None, opt=None, offset=None, hist=None)
    out = dict(d=[], u=[], part=[], batch=[], a=[], kappa=[], bdev=[])
    nb = 0
    tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
    for part, X, prev in (('train', train, None), ('val', val, tr_pts)):
        st.begin_stream(prev, model.n_var, dev)
        for i in range(0, len(X), B):
            x = X[i:i + B].to(dev)
            o = Wt.amplitude.observe(x, st)
            d = (window_level(x, tail) - st.m) / A.sd0
            u = torch.full_like(d, float('nan')); u[o.n_excl:] = o.amps
            kap = Wt.level.admit_mask(x, st)
            out['d'].append(d.cpu()); out['u'].append(u.cpu()); out['part'] += [part] * len(d); out['batch'] += [nb] * len(d)
            out['a'].append(o.a.cpu()); out['kappa'].append(kap.cpu()); out['bdev'].append(((batch_level(x) - st.m) / A.sd0).cpu())
            Wt.amplitude.expand(st, o.vm, kap)
            st.follower.update(batch_level(x), o.a)
            st.hist = torch.cat([o.hist, x[:, -1]])[-(SEG - 1):]; st.lead = False
            nb += 1
    return dict(d=torch.cat(out['d']), u=torch.cat(out['u']), part=np.array(out['part']), batch=np.array(out['batch']),
                a=torch.stack(out['a']), kappa=torch.stack(out['kappa']), bdev=torch.stack(out['bdev']))


def batch_medians(e, batch_ids=None, stride=CAL_STRIDE):
    """连续 256 窗、步长 stride 的批上逐通道中位数 → (n, C)"""
    return torch.stack([e[i:i + B].median(0).values for i in range(0, max(1, len(e) - B + 1), stride)])


def fit_predictors(ds, ent, L, device):
    """阶段 1：源域状态 → 训练线性 / 非线性预测器 → 留出段评价与标定。保存到 PRED/<ds>_<ent>_L<L>.pt"""
    torch.manual_seed(0); np.random.seed(0)
    bb = REP_BACKBONE[L]
    D = PD.load_entity(ds, ent, L)
    f = build_backbone(bb, ds, ent, 0, PD.NVAR[ds], PD.WIN, device)
    m = ArchTTA(f, PD.NVAR[ds], device, test_contiguous=PD.test_continues_train(ds, ent))
    m.calibrate(D['val'], D['train'])
    t0 = time.time()
    S = source_sequence(m, D['train'], D['val'])
    t_seq = time.time() - t0
    tr, va = S['part'] == 'train', S['part'] == 'val'
    ok = ~torch.isnan(S['u']).any(1).numpy()
    u_mu = S['u'][tr & ok].mean(0); u_sd = S['u'][tr & ok].std(0).clamp_min(1e-6)
    U = ((S['u'] - u_mu) / u_sd).nan_to_num(0.0)
    d = S['d'].to(device); U = U.to(device)
    itr = torch.from_numpy(np.where(tr & ok)[0]).to(device); iva = torch.from_numpy(np.where(va)[0]).to(device)
    C = d.shape[1]
    lin = CondPredictor(C, nonlinear=False).to(device); nn_ = CondPredictor(C, nonlinear=True).to(device)
    inv = 1 / d[itr].std(0).clamp_min(1e-6)
    lin.inv_d.copy_(inv); nn_.inv_d.copy_(inv)
    t1 = time.time(); ridge_fit(lin, d[itr], U[itr]); t_lin = time.time() - t1
    nn_.load_state_dict({**nn_.state_dict(), 'lin_w': lin.lin_w.detach().clone(), 'lin_b': lin.lin_b.detach().clone()})
    t1 = time.time(); losses = train_nn(nn_, d[itr], U[itr]); t_nn = time.time() - t1
    z = m.anchor.z.to(device)
    res = dict(ds=ds, ent=ent, L=L, C=C, u_mu=u_mu, u_sd=u_sd, losses=losses, t_seq=t_seq, t_lin=t_lin, t_nn=t_nn,
               n_train=int(len(itr)), n_val=int(len(iva)), z=m.anchor.z.cpu(), sd0=m.anchor.sd0.cpu())
    with torch.no_grad():
        dv = d[iva]
        for name, p in (('lin', lin), ('nn', nn_)):
            p.eval()
            e_tr = (d[itr] - apply(p, d[itr], U[itr])).abs(); e_va = (dv - apply(p, dv, U[iva])).abs()
            res[f'tau_w_{name}'] = torch.quantile(e_va, Q, 0).cpu()
            res[f'tau_b_{name}'] = torch.quantile(batch_medians(e_va), Q, 0).cpu()
            res[f'e_val_{name}'] = e_va.cpu(); res[f'e_train_{name}'] = e_tr.cpu()
            res[f'state_{name}'] = {k: v.cpu() for k, v in p.state_dict().items()}
        res['d_val'] = dv.cpu(); res['d_train'] = d[itr].cpu()
    res.update(a=S['a'], kappa=S['kappa'], bdev=S['bdev'], part_batch=np.array([S['part'][S['batch'] == b][0] for b in range(int(S['batch'].max()) + 1)]))
    return res


def load_predictor(ds, ent, L, kind, device):
    r = torch.load(f'{PRED}/{ds}_{ent}_L{L}.pt', weights_only=False)
    p = CondPredictor(r['C'], nonlinear=(kind == 'nn')).to(device)
    p.load_state_dict(r[f'state_{kind}']); p.eval()
    for q in p.parameters():
        q.requires_grad_(False)
    return p, r['u_mu'].to(device), r['u_sd'].to(device), r[f'tau_w_{kind}'].to(device), r[f'tau_b_{kind}'].to(device)


# ---------------- 在线 ----------------
class CondAuth(ArchTTA):
    def __init__(self, *a, variant='C0', key=None, **k):
        super().__init__(*a, **k)
        self.variant, self.key, self.rec, self.t_cond = variant, key, [], 0.0

    @torch.no_grad()
    def calibrate(self, val, train):
        out = super().calibrate(val, train)
        ds, ent = self.key
        L = int(train.shape[1])
        kind = 'lin' if self.variant == 'C3' else 'nn'
        self.pred, self.u_mu, self.u_sd, self.tau_w, self.tau_b = load_predictor(ds, ent, L, kind, self.device)
        return out

    @torch.no_grad()
    def _condition(self, x, obs):
        t0 = time.time()
        st, A = self.state, self.anchor
        d = (window_level(x, self.tail) - st.m) / A.sd0
        u = torch.zeros_like(d); u[obs.n_excl:] = (obs.amps - self.u_mu) / self.u_sd
        e = (d - self.pred(d, u)).abs()
        p_i = e <= self.tau_w; p_b = e.median(0).values <= self.tau_b
        if x.is_cuda:
            torch.cuda.synchronize()
        self.t_cond += time.time() - t0
        return d, e, p_i, p_b

    @torch.no_grad()
    def score(self, x, obs):
        st = self.state
        a_s = self.W.scoring_authorisation(obs, st, x.shape[0])
        d, e, p_i, p_b = self._condition(x, obs)
        dl2 = self.W.level.excess2(x, st); inside = dl2 == 0
        a_new = a_s * (inside | p_i).float()
        self._c = dict(e=e, p_i=p_i, p_b=p_b, inside=inside, a_s_orig=a_s, revoked=(a_s > 0) & (a_new == 0))
        return self.scorer.score(x, st, a_new if self.variant in ('C2', 'C3') else a_s)

    @torch.no_grad()
    def authorise(self, x, obs):
        auth = super().authorise(x, obs)
        a, kap, p_b = auth.follow > 0, auth.admit, self._c['p_b']
        if self.variant in ('C1', 'C2', 'C3'):
            auth.follow = (a & (kap | p_b)).float()
        self._c.update(a=a, kappa=kap, follow=auth.follow > 0)
        return auth

    def step(self, x):
        pre = dict(m=self.state.m.clone(), sd=self.state.sd.clone())
        S, obs, parts, auth = super().step(x)
        c = self._c
        E = ((1 - parts.a_s) * parts.dl2).mean(1)
        self.rec.append(dict(m=pre['m'].cpu(), sd=pre['sd'].cpu(), a=c['a'].cpu(), kappa=c['kappa'].cpu(), p_b=c['p_b'].cpu(), follow=c['follow'].cpu(),
                             emed=c['e'].median(0).values.cpu(),
                             R=parts.R.mean(1).cpu(), E=E.cpu(), S=S.cpu(), e_mean=c['e'].mean(1).cpu(), p_i=c['p_i'].float().mean(1).cpu(),
                             out_band=(~c['inside']).float().mean(1).cpu(), revoked=c['revoked'].float().mean(1).cpu(),
                             exempt_out=((c['a_s_orig'] > 0) & ~c['inside']).float().mean(1).cpu(),
                             pi_out=((c['a_s_orig'] > 0) & ~c['inside'] & c['p_i']).float().mean(1).cpu()))
        return S, obs, parts, auth


def run_task(ds, ent, bb, variant, seed=0, device=None):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, dev)
    m = CondAuth(f, PD.NVAR[ds], dev, test_contiguous=PD.test_continues_train(ds, ent), variant=variant, key=(ds, ent))
    val = m.calibrate(D['val'], D['train'])
    t0 = time.time(); s = []
    for i in range(0, len(D['test']), B):
        s.append(m.step(D['test'][i:i + B].to(dev))[0].cpu())
    pb = ('m', 'sd', 'a', 'kappa', 'p_b', 'follow', 'emed'); pw = ('R', 'E', 'S', 'e_mean', 'p_i', 'out_band', 'revoked', 'exempt_out', 'pi_out')
    return dict(test=torch.cat(s).numpy(), val=val, labels=D['test_labels'], variant=variant, t_test=time.time() - t0, t_cond=m.t_cond,
                **{k: torch.stack([r[k] for r in m.rec]) for k in pb}, **{k: torch.cat([r[k] for r in m.rec]) for k in pw},
                sd0=m.anchor.sd0.cpu(), z=m.anchor.z.cpu())
