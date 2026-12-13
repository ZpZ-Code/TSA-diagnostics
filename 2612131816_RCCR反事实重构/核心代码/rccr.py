"""B8_0_rccr（Step 28 候选架构原型，未冻结）：参照条件化反事实重构（RCCR）。
两个模块：
  ① 受保护的正常参照传输：原样调用冻结 B5_20 的参照状态更新（跟随器 m、sd，振幅区间扩展，offset o，K1b 评分授权 ã），
     关闭保序 Flow 的学习（这些参照状态只依赖原始数据与授权，与 Flow 无关，所以参照轨迹与 B5_20 相同）。
  ② 参照条件化反事实重构：Y = X − o，Q = Y − f(Y)，Â = H_ψ(Y, Q, C)，X̂ = f(Y − Â) + o，S = mean_{有效尾}((X − X̂)²)，通道平均。
     C = [m − o, z·sd, ℓ − ℓ_lo,b, ℓ − ℓ_hi,b, ℓ 有效]（ℓ 为窗口自身 64 点片段的局部对数振幅，[ℓ_lo,b, ℓ_hi,b] 为 K1b 动态区间）。
     H_ψ：逐通道共享 Conv1d(7→32, k3) → GELU → Conv1d(32→32, k3) → GELU → Conv1d(32→1, k1)，长度不变，末层零初始化。
     只在源域训练段用配对干预训练（4096 样本，batch 64，Adam 1e−3，10 epoch），测试时冻结。
分支（同一次参照回放内计算）：C1 Â = 0；C2 Â = p = (1 − ã)·sign(w − m)·relu(|w − m| − z·sd)（时间维广播）；C3 Â = H_ψ；
诊断（固定 C3 轨迹，只读）：D_id 恒等骨干（S = mean Â²）；D_fix 条件 C 换成源域固定参照（m0、sd0、无在线扩展的振幅区间）。

  python rccr.py <ds> <实体> <骨干> --check | --controlled | --online   [--seed 0]   （TimesNet 经 strict_tn.py 包装）
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn

T = '/data/datasets/zpz/warehouse/TSA'; V20 = f'{T}/baselines/A1/B5_20_k1b'
sys.path.insert(0, V20)
import run as R20                                                       # noqa: E402  冻结入口（build）
from core import adapter as AD                                          # noqa: E402
from core.config import B, SEG, S_MIN                                   # noqa: E402
from core.ops import stream_points, log_amplitude, window_level, batch_level   # noqa: E402
from core.state import Follower, OnlineState                            # noqa: E402

OUT = f'{T}/results/A1/B8_0_rccr'
DEV = torch.device('cuda')
WIN = 10
# ---- 预先固定的常数（方案第 3–4 节；不搜索）----
N_TRAIN = 4096; BATCH = 64; LR = 1e-3; EPOCHS = 10; HID = 32
D_MAGS = (0.0, 1.0, 2.0, 4.0)            # 共享正常水平迁移幅度（训练标准化单位，逐通道随机符号）
P_MAGS = (1.0, 2.0, 4.0); AMP_R = (0.5, 2.0); P_CH = 0.5
TYPES = ('level', 'amp', 'spike', 'order')
N_CTRL = 512                             # 受控验证每个场景的样本数

AD.CoordinateAdapter.learn = lambda self, x, w, st: None                # 模块②完全替换保序 Flow：不学习（Flow 保持恒等）


# ============================== 修复器 ==============================
class Repair(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(7, HID, 3, padding=1); self.c2 = nn.Conv1d(HID, HID, 3, padding=1); self.c3 = nn.Conv1d(HID, 1, 1)
        nn.init.zeros_(self.c3.weight); nn.init.zeros_(self.c3.bias)
        self.act = nn.GELU()

    def forward(self, Y, Q, Cf):
        """Y、Q (n, L, C)，Cf (n, C, 5) → Â (n, L, C)；各通道共享参数、独立处理，时间长度不变"""
        n, L, C = Y.shape
        x = torch.cat([Y.permute(0, 2, 1)[:, :, None], Q.permute(0, 2, 1)[:, :, None], Cf[..., None].expand(n, C, 5, L)], 2).reshape(n * C, 7, L)
        return self.c3(self.act(self.c2(self.act(self.c1(x))))).reshape(n, C, L).permute(0, 2, 1)


# ============================== 参照回放 ==============================
def snapshot(st, obs, W, A):
    """更新前状态：m、sd、o、K1b 动态区间 [ℓ_lo,b, ℓ_hi,b]"""
    flo = A.amp_lo.float() - torch.relu(A.v_lo - obs.vlo).float(); fhi = A.amp_hi.float() + torch.relu(obs.vhi - A.v_hi).float()
    return dict(m=st.m.float().clone(), sd=torch.as_tensor(st.sd).float().clone(), o=st.offset.float().clone(), flo=flo, fhi=fhi)


def replay(m, wins, mode, record_batches=None, step=None):
    """因果参照回放（与冻结 B5_20 的同一套更新）。mode='train'：训练段，从 m0 开始、按测试流方式更新（含区间扩展）；
    mode='val'：按 B5_20 标定的验证流协议（跟随器从 m0、不扩展区间、振幅历史接训练尾部）；mode='test'：继续 calibrate 后的状态。
    step(x, st, obs, a_s, snap) 在每批更新之前调用（评分只读状态）。→ 各批更新前快照"""
    A, W = m.anchor, m.W; n_var = m.n_var
    if mode == 'test':
        st = m.state
    else:
        st = OnlineState(follower=Follower(A.m0, A.sd0), flow=None, opt=None, offset=torch.zeros(n_var, device=DEV), hist=None)
        st.begin_stream(A.tr_tail if mode == 'val' else None, n_var, DEV); m.adapter.sync_offset(st)
        st.prev_auth = A.auth_train_tail
    snaps = []
    for i in range(0, len(wins), B):
        x = wins[i:i + B].to(DEV)
        obs = W.observe(x, st)
        a_s = W.scoring_authorisation(obs, st, x.shape[0])
        snap = snapshot(st, obs, W, A); snaps.append(snap)
        if step is not None:
            step(x, st, obs, a_s, snap)
        if mode == 'val':                                                # B5_20 验证流：只更新跟随器与 offset，不扩展区间
            st.prev_auth = obs.a; st.follower.update(batch_level(x), obs.a); m.adapter.sync_offset(st)
            st.hist = torch.cat([obs.hist, x[:, -1]])[-(SEG - 1):]; st.lead = False
        else:
            auth = W.authorise(x, obs, st)
            W.amplitude.expand(st, obs.vm, auth.admit); st.follower.update(batch_level(x), auth.follow)
            m.adapter.sync_offset(st); st.hist = torch.cat([obs.hist, x[:, -1]])[-(SEG - 1):]; st.lead = False; st.t += 1
            st.prev_auth = obs.a
    return snaps


def window_ell(obs, n):
    """窗口自身 64 点片段的对数振幅 (n, C) 与有效掩码"""
    C = obs.amps.shape[1]
    ell = torch.zeros(n, C, device=DEV); ok = torch.zeros(n, dtype=torch.bool, device=DEV)
    ell[obs.n_excl:] = obs.amps.float(); ok[obs.n_excl:] = True
    return ell, ok


def cond(snap, z, ell, ok):
    """C (n, C, 5) = [m − o, z·sd, ℓ − ℓ_lo, ℓ − ℓ_hi, 有效]"""
    n, C = ell.shape
    okf = ok[:, None].float().expand(n, C)
    return torch.stack([(snap['m'] - snap['o'])[None].expand(n, C), (z * snap['sd'])[None].expand(n, C),
                        (ell - snap['flo'][None]) * okf, (ell - snap['fhi'][None]) * okf, okf], -1)


def p_repair(x, snap, z, a_s, tail):
    w = window_level(x, tail)
    dev = w - snap['m'][None]
    return (1 - a_s) * torch.sign(dev) * torch.relu(dev.abs() - z * snap['sd'][None])        # (n, C)


@torch.no_grad()
def scores(f, Y, A_hat, tail):
    """S = mean_{有效尾}((Y − f(Y − Â))²)（= (X − X̂)²），通道平均；Â 为 (n, L, C) 或 None"""
    R = f(Y - A_hat) if A_hat is not None else f(Y)
    e = (Y - R) ** 2
    e = e[:, -tail:] if tail else e
    return e.mean(1).mean(1), R


# ============================== 源域配对干预 ==============================
def make_pair(pts, L, snap, z, A, rng, kind=None, d=None, shift_ref=True, private=True):
    """pts (Lp, C) 真实点（窗口 = 最后 L 点，64 点片段 = 最后 SEG 点）→ dict(X, o, C 输入用的 snap', target A, ℓ, ok)
    共享迁移 d（逐通道）作用于全部点，参照 m 同步平移（shift_ref）并重算 offset；私有扰动作用于随机部分通道的局部区间。"""
    Lp, C = pts.shape
    if d is None:
        d = torch.from_numpy(rng.choice([-1.0, 1.0], C) * rng.choice(D_MAGS, C)).float()
    base = pts + d[None]
    pert = base.clone()
    if private:
        kind = kind or TYPES[rng.randint(4)]
        ch = rng.rand(C) < P_CH
        if not ch.any():
            ch[rng.randint(C)] = True
        for c in np.nonzero(ch)[0]:
            if kind == 'spike':
                ln = rng.randint(1, 4); s = rng.randint(Lp - L, Lp - ln + 1)
                pert[s:s + ln, c] += rng.choice([-1, 1]) * rng.choice(P_MAGS)
            else:
                s = rng.randint(Lp - L, Lp - 2)                                  # 区间 [s, Lp)，长度 ≥ 2（至窗口末端）
                seg = pert[s:, c]
                if kind == 'level':
                    pert[s:, c] = seg + rng.choice([-1, 1]) * rng.choice(P_MAGS)
                elif kind == 'amp':
                    mu = seg.mean(); pert[s:, c] = mu + rng.choice(AMP_R) * (seg - mu)
                else:
                    pert[s:, c] = seg[torch.from_numpy(rng.permutation(len(seg)))]
    snap2 = dict(snap)
    if shift_ref:
        m2 = snap['m'].cpu() + d
        snap2 = dict(snap, m=m2.to(DEV), o=(m2 - torch.minimum(torch.maximum(m2, A.lo_b.float().cpu()), A.hi_b.float().cpu())).to(DEV))
    ell = log_amplitude(pert[-SEG:][None].to(DEV)).float()[0]
    return dict(X=pert[-L:], Xn=base[-L:], target=(pert - base)[-L:], snap=snap2, ell=ell, kind=kind if private else 'none', d=d)


def collect(f, items, z, A, tail):
    """样本列表 → 张量（逐样本的状态、条件、Y、Q、p、目标）"""
    X = torch.stack([it['X'] for it in items]).to(DEV); tgt = torch.stack([it['target'] for it in items]).to(DEV)
    o = torch.stack([it['snap']['o'] for it in items]); Y = X - o[:, None]
    ell = torch.stack([it['ell'] for it in items]); ok = torch.ones(len(items), dtype=torch.bool, device=DEV)
    Cf = torch.cat([cond(it['snap'], z, ell[j:j + 1], ok[j:j + 1]) for j, it in enumerate(items)])
    with torch.no_grad():
        Q = torch.cat([Y[i:i + 256] - f(Y[i:i + 256]) for i in range(0, len(Y), 256)])
    flo = torch.stack([it['snap']['flo'] for it in items]); fhi = torch.stack([it['snap']['fhi'] for it in items])
    a_s = ((ell >= flo) & (ell <= fhi)).float()
    mref = torch.stack([it['snap']['m'] for it in items]); sd = torch.stack([it['snap']['sd'] for it in items])
    w = window_level(X, tail); dev = w - mref
    p = (1 - a_s) * torch.sign(dev) * torch.relu(dev.abs() - z * sd)
    return dict(X=X, Y=Y, Q=Q, C=Cf, target=tgt, p=p, kind=[it['kind'] for it in items])


def source_points(D, L):
    tr = stream_points(D['train']); va_new = stream_points(D['val'])[L - WIN:]
    return tr, torch.cat([tr, va_new])


def train_repair(f, m, D, L, tail, seed):
    """训练段因果回放 → 2048 个源域窗口 × {正常传输, 异常干预} = 4096 个样本 → 训练 H_ψ"""
    t0 = time.time(); A = m.anchor; z = A.z.float()
    snaps = replay(m, D['train'], 'train')
    tr, _ = source_points(D, L); Lp = max(L, SEG)
    nw = D['train'].shape[0]; ok_idx = np.arange(nw)[np.arange(nw) + L - 1 >= Lp - 1]
    rng = np.random.RandomState(3000 + seed)
    idx = np.sort(rng.choice(ok_idx, N_TRAIN // 2, replace=len(ok_idx) < N_TRAIN // 2))
    items = []
    for i in idx:
        e = i + L - 1; pts = tr[e - Lp + 1:e + 1]; snap = snaps[i // B]
        d = torch.from_numpy(rng.choice([-1.0, 1.0], pts.shape[1]) * rng.choice(D_MAGS, pts.shape[1])).float()
        items.append(make_pair(pts, L, snap, z, A, rng, d=d, private=False))           # 正常传输：目标 0
        items.append(make_pair(pts, L, snap, z, A, rng, d=d, private=True))            # 异常干预：目标 A
    T_ = collect(f, items, z, A, tail)
    torch.manual_seed(seed); H = Repair().to(DEV); opt = torch.optim.Adam(H.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed); losses = []
    for ep in range(EPOCHS):
        perm = torch.randperm(len(items), generator=g); tot = 0.0
        for b0 in range(0, len(items), BATCH):
            j = perm[b0:b0 + BATCH].to(DEV)
            loss = ((H(T_['Y'][j], T_['Q'][j], T_['C'][j]) - T_['target'][j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(j)
        losses.append(tot / len(items))
    H.eval()
    for p_ in H.parameters():
        p_.requires_grad_(False)
    return H, dict(train_loss=losses, n_train=len(items), n_train_batches_replayed=len(snaps), sec_train=round(time.time() - t0, 1),
                   n_params=int(sum(p_.numel() for p_ in H.parameters())))


def setup(ds, ent, bb, seed):
    D, f, m = R20.build(ds, ent, bb, seed, DEV)
    for p_ in f.parameters():
        p_.requires_grad_(False)
    m.calibrate(D['val'], D['train'])
    L = D['train'].shape[1]; tail = int(getattr(f, 'tail', 0) or 0)
    return D, f, m, L, tail


def wsum(f):
    return float(sum(p_.double().sum() for p_ in f.parameters()))


# ============================== 受控验证（第 7 节）==============================
def controlled(ds, ent, bb, seed):
    t0 = time.time(); D, f, m, L, tail = setup(ds, ent, bb, seed); ws0 = wsum(f); A = m.anchor; z = A.z.float()
    H, tinfo = train_repair(f, m, D, L, tail, seed)
    snaps = replay(m, D['val'], 'val')                                       # 源域留出段（验证段，不参与修复器训练）
    _, full = source_points(D, L); ntr = stream_points(D['train']).shape[0]; Lp = max(L, SEG)
    nv = D['val'].shape[0]; ok_idx = np.arange(nv)[ntr + WIN - 1 + np.arange(nv) >= Lp - 1]
    rng = np.random.RandomState(4000 + seed); idx = np.sort(rng.choice(ok_idx, N_CTRL, replace=len(ok_idx) < N_CTRL))
    C = D['val'].shape[2]
    scen = {}
    zero_d = torch.zeros(C)
    for nm, kw in (('N0', dict(d=zero_d, private=False)), ('SH', dict(private=False)),
                   ('LA_level', dict(d=zero_d, kind='level')), ('LA_amp', dict(d=zero_d, kind='amp')), ('LA_spike', dict(d=zero_d, kind='spike')),
                   ('LA_order', dict(d=zero_d, kind='order')), ('CO', dict()),
                   ('UNI_early', dict(private=False, shift_ref=False)), ('UNI_late', dict(private=False, shift_ref=True))):
        items = []
        for i in idx:
            e = ntr + WIN - 1 + i; pts = full[e - Lp + 1:e + 1]; snap = snaps[i // B]
            kw2 = dict(kw)
            if nm.startswith('UNI'):                                            # 持续单方向偏移：全部通道同号 +4
                kw2['d'] = torch.full((C,), 4.0)
            items.append(make_pair(pts, L, snap, z, A, rng, **kw2))
        T_ = collect(f, items, z, A, tail)
        if nm.startswith('UNI'):                                                # 反例：偏移本身被视为异常，"真实修复"取为偏移量
            T_['target'] = T_['target'] + torch.stack([it['d'] for it in items]).to(DEV)[:, None]
        with torch.no_grad():
            Ah = torch.cat([H(T_['Y'][j:j + 256], T_['Q'][j:j + 256], T_['C'][j:j + 256]) for j in range(0, len(items), 256)])
            Ap = T_['p'][:, None].expand_as(T_['Y'])
            r = {}
            S1, R1 = scores(f, T_['Y'], None, tail)
            for br, Ahat in (('C1', torch.zeros_like(Ah)), ('C2', Ap), ('C3', Ah)):
                S, Rr = scores(f, T_['Y'], Ahat, tail)
                err = ((Ahat - T_['target']) ** 2).mean((1, 2)); rms = Ahat.pow(2).mean((1, 2)).sqrt()
                bchg = ((Rr - R1) ** 2)[:, -tail:].mean((1, 2)).sqrt() if tail else ((Rr - R1) ** 2).mean((1, 2)).sqrt()
                r[br] = dict(S=S.cpu().numpy(), err=err.cpu().numpy(), rms=rms.cpu().numpy(), backbone_change=bchg.cpu().numpy())
            r['D_id'] = dict(S=(Ah[:, -tail:] if tail else Ah).pow(2).mean((1, 2)).cpu().numpy())
            r['target_rms'] = T_['target'].pow(2).mean((1, 2)).sqrt().cpu().numpy()
            r['S_C1'] = S1.cpu().numpy()
        scen[nm] = r
    # ---- 汇总 ----
    out = dict(ds=ds, entity=ent, backbone=bb, seed=seed, L=L, tail=tail, train=tinfo, backbone_unchanged=wsum(f) == ws0, sec=round(time.time() - t0, 1))
    an = ['LA_level', 'LA_amp', 'LA_spike', 'LA_order', 'CO']
    for br in ('C1', 'C2', 'C3'):
        out[f'{br}_综合恢复MSE'] = float(np.mean([scen[k][br]['err'].mean() for k in an]))
        for k in scen:
            out[f'{br}_{k}_恢复MSE'] = float(scen[k][br]['err'].mean()); out[f'{br}_{k}_修复RMS中位'] = float(np.median(scen[k][br]['rms']))
            out[f'{br}_{k}_S中位'] = float(np.median(scen[k][br]['S'])); out[f'{br}_{k}_骨干重构变化中位'] = float(np.median(scen[k][br]['backbone_change']))
    out['注入异常RMS中位'] = float(np.median(np.concatenate([scen[k]['target_rms'] for k in an])))
    out['C3_N0_修复RMS中位'] = float(np.median(scen['N0']['C3']['rms']))
    out['C3_N0_S比C1中位'] = float(np.median(scen['N0']['C3']['S'] / np.maximum(scen['N0']['S_C1'], 1e-30)))
    out['C3_异常_S比C1中位'] = float(np.median(np.concatenate([scen[k]['C3']['S'] / np.maximum(scen[k]['S_C1'], 1e-30) for k in an])))
    out['C2_N0_S比C1中位'] = float(np.median(scen['N0']['C2']['S'] / np.maximum(scen['N0']['S_C1'], 1e-30)))
    out['C2_异常_S比C1中位'] = float(np.median(np.concatenate([scen[k]['C2']['S'] / np.maximum(scen[k]['S_C1'], 1e-30) for k in an])))
    from sklearn.metrics import roc_auc_score
    for br in ('C1', 'C2', 'C3', 'D_id'):
        for k in an + ['SH', 'UNI_early', 'UNI_late']:
            s0, s1 = scen['N0'][br]['S'], scen[k][br]['S']
            out[f'{br}_{k}_AUROC对N0'] = float(roc_auc_score(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]))
    out['UNI_late与SH输入相同的说明'] = 'UNI_late 的输入、参照与 SH 的构造相同（偏移 +4、参照同步平移），模型输出必然相同，持续单方向偏移在参照跟随后不可辨识'
    out['C3_UNI_late_vs_SH_S中位'] = [float(np.median(scen['UNI_late']['C3']['S'])), float(np.median(scen['SH']['C3']['S']))]
    out['判定'] = dict(恢复MSE_C3低于C2=out['C3_综合恢复MSE'] < out['C2_综合恢复MSE'],
                     正常修复RMS不超10pct=out['C3_N0_修复RMS中位'] <= 0.1 * out['注入异常RMS中位'],
                     正常残差不膨胀=out['C3_N0_S比C1中位'] <= 1.2, 异常残差不抵消=out['C3_异常_S比C1中位'] >= 0.9)
    od = f'{OUT}/controlled/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    json.dump(out, open(f'{od}/{ent}.json', 'w'), indent=1, ensure_ascii=False)
    torch.save(H.state_dict(), f'{od}/{ent}_H.pt')
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(('C1_', 'C2_', 'C3_', 'D_id_')) or k in ('C2_综合恢复MSE', 'C3_综合恢复MSE')}, ensure_ascii=False, default=str))


# ============================== 公开集在线（第 8 节）==============================
def online(ds, ent, bb, seed):
    t0 = time.time(); D, f, m, L, tail = setup(ds, ent, bb, seed); ws0 = wsum(f); A = m.anchor; z = A.z.float()
    H, tinfo = train_repair(f, m, D, L, tail, seed)
    fixed = dict(m=A.m0.float(), sd=A.sd0.float(), o=torch.zeros_like(A.m0).float(), flo=A.amp_lo.float(), fhi=A.amp_hi.float())
    rec = {s: {k: [] for k in ('C1', 'C2', 'C3', 'D_id', 'D_fix', 'rmsA', 'bchg', 'cross')} for s in ('val', 'test')}
    ph = {'s': 'val'}

    def step(x, st, obs, a_s, snap):
        n = x.shape[0]; ell, ok = window_ell(obs, n)
        Y = x - snap['o'][None, None]
        with torch.no_grad():
            S1, R1 = scores(f, Y, None, tail); Q = Y - R1
            p = p_repair(x, snap, z, a_s, tail)
            S2, _ = scores(f, Y, p[:, None].expand_as(Y), tail)
            Ah = H(Y, Q, cond(snap, z, ell, ok))
            S3, R3 = scores(f, Y, Ah, tail)
            fs = dict(fixed, o=snap['o'])                                       # 源域固定参照（在当前适配坐标中的位置 m0 − o）
            Af = H(Y, Q, cond(fs, z, ell, ok)); S4, _ = scores(f, Y, Af, tail)
            Sid = (Ah[:, -tail:] if tail else Ah).pow(2).mean(1).mean(1)
            qt = Q[:, -tail:] if tail else Q
            cross = (2 * qt.mean(1) * p).mean(1)                                 # C2 中的残差抵消项 2⟨Q, p⟩/n（通道平均）
        R_ = rec[ph['s']]
        for k, v in (('C1', S1), ('C2', S2), ('C3', S3), ('D_id', Sid), ('D_fix', S4), ('rmsA', Ah.pow(2).mean((1, 2)).sqrt()),
                     ('bchg', ((R3 - R1) ** 2)[:, -tail:].mean((1, 2)).sqrt() if tail else ((R3 - R1) ** 2).mean((1, 2)).sqrt()), ('cross', cross)):
            R_[k].append(v.float().cpu())

    replay(m, D['val'], 'val', step=step)                                       # 验证流：先评分、再更新（B5_20 标定协议）
    ph['s'] = 'test'; ts = time.time()
    replay(m, D['test'], 'test', step=step)                                     # 测试流：继承 calibrate 后的状态
    tsec = time.time() - ts
    od = f'{OUT}/online/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/{ent}.npz', test_labels=np.asarray(D['test_labels']).astype(np.int8),
                        **{f'{s}_{k}': torch.cat(v).numpy() for s in rec for k, v in rec[s].items()})
    torch.save(H.state_dict(), f'{od}/{ent}_H.pt')
    info = dict(ds=ds, entity=ent, backbone=bb, seed=seed, L=L, tail=tail, train=tinfo, backbone_unchanged=wsum(f) == ws0,
                strict_timesnet=R20.strict_timesnet(), sec_total=round(time.time() - t0, 1), sec_test=round(tsec, 1),
                ms_per_batch=1000 * tsec / max(1, (D['test'].shape[0] + B - 1) // B))
    json.dump(info, open(f'{od}/{ent}.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(info, ensure_ascii=False))


# ============================== 第 6 节核验 ==============================
def check(ds, ent, bb, seed):
    D, f, m, L, tail = setup(ds, ent, bb, seed); ws0 = wsum(f); A = m.anchor; z = A.z.float(); res = {}
    H = Repair().to(DEV).eval()                                                  # 零初始化末层：Â ≡ 0
    snaps = []

    def grab(x, st, obs, a_s, snap):
        if len(snaps) < 2:
            snaps.append((x.clone(), obs, a_s.clone(), snap))
    replay(m, D['val'], 'val', step=grab)
    x, obs, a_s, snap = snaps[1]; n = x.shape[0]; ell, ok = window_ell(obs, n)
    Y = x - snap['o'][None, None]
    with torch.no_grad():
        S1, R1 = scores(f, Y, None, tail); Q = Y - R1
        Ah = H(Y, Q, cond(snap, z, ell, ok)); S3, _ = scores(f, Y, Ah, tail)
        res['1_Â=0时C3=C1_最大差'] = float((S3 - S1).abs().max()); res['1_Â全零'] = bool((Ah == 0).all())
        # 3 平移不变：输入、参照、offset 同步平移 c
        Hr = Repair().to(DEV).eval(); torch.manual_seed(1)
        for p_ in Hr.parameters():
            nn.init.normal_(p_, 0, 0.2)
        c = 1.7
        s2 = dict(snap, m=snap['m'] + c, o=snap['o'] + c)
        Ya = x - snap['o'][None, None]; Yb = (x + c) - s2['o'][None, None]
        Aa = Hr(Ya, Ya - f(Ya), cond(snap, z, ell, ok)); Ab = Hr(Yb, Yb - f(Yb), cond(s2, z, ell, ok))
        Xa = f(Ya - Aa) + snap['o'][None, None]; Xb = f(Yb - Ab) + s2['o'][None, None]
        res['3_平移后Y_最大差'] = float((Ya - Yb).abs().max()); res['3_平移后Â_最大相对差'] = float((Aa - Ab).abs().max() / Aa.abs().max().clamp_min(1e-12))
        res['3_平移后X−X̂_最大差'] = float(((x - Xa) - ((x + c) - Xb)).abs().max())
        # 4 恒等骨干：S = mean Â²
        ident = lambda y: y
        Sid, _ = scores(ident, Ya, Aa, tail)
        res['4_恒等骨干_S=meanÂ²_最大相对差'] = float(((Sid - ((Aa[:, -tail:] if tail else Aa) ** 2).mean(1).mean(1)).abs() / Sid.abs().clamp_min(1e-12)).max())
        # 5 严格平移等变骨干（时间方向线性平滑，保常数）与常量修复 p：新残差 = Q + p
        k = torch.tensor([0.25, 0.5, 0.25], device=DEV)
        def smooth(y):
            yp = torch.cat([y[:, :1], y, y[:, -1:]], 1)
            return k[0] * yp[:, :-2] + k[1] * yp[:, 1:-1] + k[2] * yp[:, 2:]
        p_real = p_repair(x, snap, z, a_s, tail)
        torch.manual_seed(2); p = torch.randn_like(p_real) * (p_real == 0) + p_real          # 本批真实 p 多为 0：恒等式对任意常量 p 成立，用随机常量补齐
        P = p[:, None].expand_as(Ya)
        Qs = Ya - smooth(Ya); newres = Ya - smooth(Ya - P)
        res['5_等变骨干_新残差=Q+p_最大差'] = float((newres - (Qs + P)).abs().max())
        # 也在 RevIN 骨干上检验（若当前骨干为 PatchTST/iTransformer，近似等变）
        newres_f = Ya - f(Ya - P); Qf = Ya - f(Ya)
        res['5b_当前骨干_新残差−(Q+p)_相对最大差'] = float(((newres_f - (Qf + P)).abs().max() / (Qf + P).abs().max().clamp_min(1e-12)))
        # 6 残差抵消项
        qt, pt = (Qs[:, -tail:], P[:, -tail:]) if tail else (Qs, P)
        lhs = ((qt + pt) ** 2).sum((1, 2)) - (qt ** 2).sum((1, 2)) - (pt ** 2).sum((1, 2)); rhs = 2 * (qt * pt).sum((1, 2))
        scale = (qt ** 2).sum((1, 2)) + (pt ** 2).sum((1, 2))
        res['6_||Q+p||²−||Q||²−||p||²=2⟨Q,p⟩_最大差_相对(‖Q‖²+‖p‖²)'] = float(((lhs - rhs).abs() / scale.clamp_min(1e-12)).max())
        res['6_本批真实p非零的单元数'] = int((p_real != 0).sum())
        # 真实骨干、真实 p：C2 = R + E + 抵消项（仅对平移等变骨干严格成立）
        Pr = p_real[:, None].expand_as(Ya)
        S2r, _ = scores(f, Ya, Pr, tail); qf = Qf[:, -tail:] if tail else Qf
        approx = (qf ** 2).mean(1).mean(1) + (p_real ** 2).mean(1) + 2 * (qf.mean(1) * p_real).mean(1)
        res['6b_当前骨干_C2与(R+p²+2q̄p)最大相对差'] = float(((S2r - approx).abs() / S2r.abs().clamp_min(1e-12)).max())
    # 7 因果：同一批内改动第 100 个窗口之后的输入，前 100 个窗口分数不变（逐窗口独立计算）
    with torch.no_grad():
        x2 = x.clone(); x2[100:] += 3.0
        Y2 = x2 - snap['o'][None, None]; S1b, _ = scores(f, Y2, None, tail)
        res['7_因果_前100窗口分数最大差'] = float((S1b[:100] - S1[:100]).abs().max()); res['7_对照_后续窗口差'] = float((S1b[100:] - S1[100:]).abs().max())
    res['7_评分在批更新之前（结构保证：replay 先调用 step 再更新）'] = True
    res['2_骨干参数不变'] = wsum(f) == ws0; res['2_骨干不求梯度'] = all(not p_.requires_grad for p_ in f.parameters())
    od = f'{OUT}/check'; os.makedirs(od, exist_ok=True); json.dump(res, open(f'{od}/{ds}_{bb}.json', 'w'), indent=1, ensure_ascii=False)
    for k_, v in res.items():
        print(f'{k_}: {v}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--check', action='store_true'); g.add_argument('--controlled', action='store_true'); g.add_argument('--online', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(4)
    (check if a.check else controlled if a.controlled else online)(a.ds, a.entity, a.backbone, a.seed)
