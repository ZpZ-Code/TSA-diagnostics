"""B5_21_evdir（Step 25 原型，未冻结）：异常证据约束下的保序流更新方向。
冻结的 B5_20_k1b 源码不改：只读导入其入口，只替换 CoordinateAdapter.learn（保序流在线更新）；评分 S = R + E、正常参照、跟随器、
offset、交叉授权、K1b 全部不变。验证流本来就不学习保序流，所以三个分支的验证分数与阈值相同。

  python run_evdir.py <ds> <实体> <骨干> --mode A0|A1|A2 [--seed 0]     （TimesNet 经 benchmark/code/strict_tn.py 包装）

每个测试批（打分 → 授权 → 更新统计状态与 offset → 学习保序流）：
  ω_i   原有相依见证学习授权（逐窗口 0/1）
  E_i   打分时的窗口聚合水平证据 mean_c (1 − ã)·dl²（与本批输出分数中的 E 相同）
  N = {ω_i = 1 且 E_i = 0}（可信候选正常）  P = {E_i > 0}（证据保护集合）；本批内固定
  L(φ)  冻结实现的加权重构损失 Σ ω e / Σ ω（e 为逐窗口逐通道适配残差，与 adapter.learn 相同表达式）
  G(φ)  mean_{P} R_i − mean_{N} R_i，R_i = mean_c e_ic；全部在更新后的 offset、同一输入上计算
  d0    冻结 Adam 用原学习梯度产生的实际参数位移
分支：
  A0  冻结原更新（直接调用原 learn），另在 φ 处求 g = ∇L、h = ∇G 并在 φ + d0 处核验 L、G（只记录，不干预）
  A1  d* = d0，有限步长核验
  A2  d* = argmin_{gᵀd ≤ 0, hᵀd ≥ 0} ½‖d − d0‖²（两约束主动集闭式解），有限步长核验
有限步长核验（A1、A2）：η ∈ {1, 1/2, 1/4}，接受第一个满足 L(φ + ηd*) ≤ L(φ)、G(φ + ηd*) ≥ G(φ) 的候选（只有浮点舍入容差：
  L 为 1e−6·|L(φ)|，G 为 1e−6·(mean_P R + mean_N R)）；接受时提交该参数并保留 Adam 由原梯度产生的候选动量状态；
  全部不满足、或 d* 退化为零时，恢复参数与 Adam 全部状态（含 step 计数）。
回退：ω 全为 0 → 不学习（与原实现相同）；N 或 P 为空 → 原 B5_20 更新（直接调用原 learn）。
输出 results/A1/B5_21_evdir/<分支>/<ds>/<骨干>/seed<s>/<实体>.npz（分数与逐窗口记录）、<实体>_batches.json（逐批学习记录）、<实体>.json（摘要）
"""
import argparse, json, os, sys, time

import numpy as np
import torch

T = '/data/datasets/zpz/warehouse/TSA'; V = f'{T}/baselines/A1/B5_20_k1b'
sys.path.insert(0, V)
import run as R20                                       # noqa: E402  冻结入口，只读
from core import scorer as SC, adapter as AD, model as MD  # noqa: E402

OUT = f'{T}/results/A1/B5_21_evdir'
MODE = {'m': 'A0'}
CUR = {}                                                # 当前批打分时的窗口 E
REC = {'phase': None, 'val_S': [], 'val_R': [], 'test_S': [], 'test_R': [], 'test_E': []}
BL = []                                                 # 逐批学习记录
WL = {'N': [], 'P': [], 'Rb': [], 'Ra': []}             # 逐窗口：集合与学习前 / 后的适配残差（离线诊断）
TOL = 1e-6


# ---------------- 打分钩子：记录本批 E（不改分数）----------------
_orig_score = SC.AnomalyScorer.score


def score_hook(self, x, st, a_s):
    p = _orig_score(self, x, st, a_s)
    E = ((1 - a_s) * p.dl2).mean(1)
    CUR['E'] = E.detach()
    ph = REC['phase']
    if ph is not None:
        REC[f'{ph}_S'].append(p.S.mean(1).cpu()); REC[f'{ph}_R'].append(p.R.mean(1).cpu())
        if ph == 'test':
            REC['test_E'].append(E.cpu())
    return p


_orig_cal = MD.ArchTTA.calibrate


def cal_hook(self, val, train):
    REC['phase'] = 'val'
    vs = _orig_cal(self, val, train)
    REC['phase'] = 'test'
    return vs


# ---------------- 工具 ----------------
def flat(ts):
    return torch.cat([t.reshape(-1) for t in ts]).double()


def unflat(v, like):
    out, i = [], 0
    for t in like:
        n = t.numel(); out.append(v[i:i + n].reshape(t.shape).to(t.dtype)); i += n
    return out


def snap_opt(opt):
    return {p: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()} for g in opt.param_groups for p in g['params']}


def restore_opt(opt, s):
    for p, d in s.items():
        if d:
            opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
        else:
            opt.state.pop(p, None)


def project(d0, g, h):
    """argmin ½‖d − d0‖²  s.t. gᵀd ≤ 0, hᵀd ≥ 0。写成 aₖᵀd ≤ 0（a1 = g, a2 = −h）；零梯度约束恒满足（0 ≤ 0）而略去。
    枚举主动集 ∅ / {1} / {2} / {1,2}：每种取对应面上的正交投影，保留可行者中离 d0 最近的（凸二次规划，投影必在其中）。
    两约束共线：同向时与单约束等价；反向时可行集为超平面 a1ᵀd = 0。→ (d*, 主动集描述)"""
    A = [(nm, a) for nm, a in (('L', g), ('G', -h)) if float(a.norm()) > 0]
    feas = lambda d: all(float(a @ d) <= 1e-12 * float(a.norm()) * max(float(d.norm()), 1e-300) for _, a in A)
    if feas(d0):
        return d0, 'none'
    cands = []
    for nm, a in A:
        d = d0 - (a @ d0) / (a @ a) * a
        if feas(d):
            cands.append((d, nm))
    if len(A) == 2:
        a1, a2 = A[0][1], A[1][1]
        M = torch.stack([torch.stack([a1 @ a1, a1 @ a2]), torch.stack([a2 @ a1, a2 @ a2])])
        det = M[0, 0] * M[1, 1] - M[0, 1] ** 2
        if float(det) > 1e-12 * float(M[0, 0] * M[1, 1]):
            lam = torch.linalg.solve(M, torch.stack([a1 @ d0, a2 @ d0]))
            if bool((lam >= 0).all()):
                d = d0 - lam[0] * a1 - lam[1] * a2
                if feas(d):
                    cands.append((d, 'L+G'))
        elif float(a1 @ a2) < 0:                                # 反向共线：可行集 = 超平面
            d = d0 - (a1 @ d0) / (a1 @ a1) * a1
            if feas(d):
                cands.append((d, 'L+G共线'))
    if not cands:
        return torch.zeros_like(d0), '无可行解'
    return min(cands, key=lambda c: float((c[0] - d0).norm()))


# ---------------- 学习钩子 ----------------
_orig_learn = AD.CoordinateAdapter.learn


def learn_hook(self, x, wgt, st):
    t0 = time.time(); mode = MODE['m']
    om = wgt[:, 0] > 0; E = CUR['E']
    Nm, Pm = om & (E == 0), E > 0
    B = x.shape[0]
    WL['N'].append(Nm.cpu().numpy().astype(np.int8)); WL['P'].append(Pm.cpu().numpy().astype(np.int8))
    nanw = np.full(B, np.nan, np.float32)
    rec = dict(b=len(BL), n_omega=int(om.sum()), nN=int(Nm.sum()), nP=int(Pm.sum()))
    params = [st.flow.theta, st.flow.beta]
    haveNP = bool(Nm.any() and Pm.any())
    if wgt.sum() <= 0:                                           # 与原实现相同：不学习
        rec['case'] = 'no_learn'; WL['Rb'].append(nanw); WL['Ra'].append(nanw)
        rec['t'] = time.time() - t0; BL.append(rec); return
    xin = x - st.offset
    with torch.enable_grad():
        e = self._err(xin, st.flow)
        L = (e * wgt).sum() / wgt.sum()
        if not torch.isfinite(L):                                # 与原实现相同：跳过
            rec['case'] = 'nonfinite'; WL['Rb'].append(nanw); WL['Ra'].append(nanw)
            rec['t'] = time.time() - t0; BL.append(rec); return
        Rw = e.mean(1)
        if haveNP:
            G = Rw[Pm].mean() - Rw[Nm].mean()
            gl = torch.autograd.grad(L, params, retain_graph=True); hl = torch.autograd.grad(G, params)
    phi = [p.detach().clone() for p in params]; ostate = snap_opt(st.opt)
    Rb = Rw.detach()
    L0 = float(L)

    @torch.no_grad()
    def evalLG(ps):
        for p, v in zip(params, ps):
            p.data.copy_(v)
        ee = self._err(xin, st.flow); LL = float((ee * wgt).sum() / wgt.sum()); RR = ee.mean(1)
        GG = float(RR[Pm].mean() - RR[Nm].mean()) if haveNP else float('nan')
        return LL, GG, RR

    if mode == 'A0' or not haveNP:
        # 冻结原更新：直接调用原 learn（它自己重算损失并 Adam 一步）
        t1 = time.time(); _orig_learn(self, x, wgt, st); rec['t_orig'] = time.time() - t1
        new = [p.detach().clone() for p in params]
        rec['move'] = float((flat(new) - flat(phi)).norm())
        if haveNP:                                               # A0 的原始候选方向局部核验（只记录）
            g, h = flat(gl), flat(hl); d0 = flat(new) - flat(phi)
            Ld, Gd, Ra = evalLG(new)
            scaleG = float(Rw[Pm].mean() + Rw[Nm].mean())
            rec.update(case='A0_np', L0=L0, G0=float(G), L_d0=Ld, G_d0=Gd, gd0=float(g @ d0), hd0=float(h @ d0),
                       cos_gh=float(g @ h / (g.norm() * h.norm() + 1e-300)), norm_d0=float(d0.norm()), scaleG=scaleG,
                       L_new=Ld, G_new=Gd, eta=1.0)
            WL['Rb'].append(Rb.cpu().numpy().astype(np.float32)); WL['Ra'].append(Ra.cpu().numpy().astype(np.float32))
        else:
            rec['case'] = 'fallback_noNP'; WL['Rb'].append(nanw); WL['Ra'].append(nanw)
        rec['t'] = time.time() - t0; BL.append(rec); return

    # ---- A1 / A2：N、P 均非空 ----
    st.opt.zero_grad()
    for p, gi in zip(params, gl):
        p.grad = gi.clone()
    st.opt.step()                                                # 与冻结实现相同的梯度 → Adam 候选（含动量状态）
    cand_state = snap_opt(st.opt)
    g, h = flat(gl), flat(hl); d0 = flat([p.detach() for p in params]) - flat(phi)
    scaleG = float(Rw[Pm].mean() + Rw[Nm].mean())
    Ld, Gd, _ = evalLG([p + v for p, v in zip(phi, unflat(d0, phi))])     # 原始候选方向的局部核验
    rec.update(case=f'{mode}_np', L0=L0, G0=float(G), L_d0=Ld, G_d0=Gd, gd0=float(g @ d0), hd0=float(h @ d0),
               cos_gh=float(g @ h / (g.norm() * h.norm() + 1e-300)), norm_d0=float(d0.norm()), scaleG=scaleG)
    if mode == 'A2':
        ds, act = project(d0, g, h)
    else:
        ds, act = d0, 'none'
    rec.update(active=act, proj_on=act != 'none', norm_ds=float(ds.norm()),
               cos_d0_ds=float(d0 @ ds / (d0.norm() * ds.norm() + 1e-300)), rel_shift=float((ds - d0).norm() / (d0.norm() + 1e-300)),
               gds=float(g @ ds), hds=float(h @ ds))
    eta, out = 0.0, None
    if float(ds.norm()) > 1e-12 * max(float(d0.norm()), 1e-300):
        tolL, tolG = TOL * abs(L0), TOL * scaleG
        for et in (1.0, 0.5, 0.25):
            cand = [p + v for p, v in zip(phi, unflat(et * ds, phi))]
            Lc, Gc, Rc = evalLG(cand)
            if Lc <= L0 + tolL and Gc >= float(G) - tolG:
                eta, out = et, (cand, Lc, Gc, Rc); break
    else:
        eta = -1.0                                               # d* 退化为零
    if out is not None:                                          # 接受：提交实际参数，保留 Adam 候选动量状态
        with torch.no_grad():
            for p, v in zip(params, out[0]):
                p.data.copy_(v)
        restore_opt(st.opt, cand_state)
        rec.update(eta=eta, L_new=out[1], G_new=out[2], move=float((flat(out[0]) - flat(phi)).norm()))
        WL['Ra'].append(out[3].cpu().numpy().astype(np.float32))
    else:                                                        # 拒绝：恢复参数与 Adam 全部状态（含 step）
        with torch.no_grad():
            for p, v in zip(params, phi):
                p.data.copy_(v)
        restore_opt(st.opt, ostate)
        rec.update(eta=eta, L_new=L0, G_new=float(G), move=0.0)
        WL['Ra'].append(Rb.cpu().numpy().astype(np.float32))
    st.opt.zero_grad()
    WL['Rb'].append(Rb.cpu().numpy().astype(np.float32))
    rec['t'] = time.time() - t0; BL.append(rec)


SC.AnomalyScorer.score = score_hook
MD.ArchTTA.calibrate = cal_hook
AD.CoordinateAdapter.learn = learn_hook


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
    ap.add_argument('--mode', required=True, choices=['A0', 'A1', 'A2']); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); MODE['m'] = a.mode; ds, ent, bb, seed = a.ds, a.entity, a.backbone, a.seed
    torch.set_num_threads(4); t0 = time.time()
    scores, val, labels, m, rec = R20.run(ds, ent, bb, seed, torch.device('cuda'))
    cat = lambda k: torch.cat(REC[k]).numpy()
    od = f'{OUT}/{a.mode}/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/{ent}.npz', test_S=cat('test_S'), test_R=cat('test_R'), test_E=cat('test_E'), val_S=cat('val_S'), val_R=cat('val_R'),
                        test_labels=np.asarray(labels).astype(np.int8), **{f'w_{k}': np.concatenate(v) for k, v in WL.items()})
    json.dump(BL, open(f'{od}/{ent}_batches.json', 'w'))                               # 逐批学习记录
    info = dict(ds=ds, entity=ent, backbone=bb, seed=seed, mode=a.mode, strict_timesnet=R20.strict_timesnet(), sec=round(time.time() - t0, 1),
                n_batches=len(BL), S_vs_run_maxabs=float(np.abs(cat('test_S').astype(np.float64) - scores).max()))
    fz = f'{R20.OUT}/{ds}/{bb}/seed{seed}/{ent}/alpha1.0/B5_20/test_scores_w_tta.npy'
    if os.path.isfile(fz):
        r = np.load(fz).astype(np.float64); s = cat('test_S').astype(np.float64)
        info['S_vs_frozen_maxrel'] = float((np.abs(r - s) / np.maximum(np.abs(r), 1e-12)).max())
        info['S_vs_frozen_median_rel'] = float(np.median(np.abs(r - s) / np.maximum(np.abs(r), 1e-12)))
    acc = [r for r in BL if r.get('case', '').endswith('_np') and r.get('eta', 0) > 0]
    info['finite_step_violations'] = int(sum(1 for r in acc if a.mode != 'A0' and (r['L_new'] > r['L0'] + TOL * abs(r['L0']) or r['G_new'] < r['G0'] - TOL * r['scaleG'])))
    json.dump(info, open(f'{od}/{ent}.json', 'w'), indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
