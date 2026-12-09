"""B5_9_cau：反事实适应效用学习（Counterfactual Adaptation Utility Learning）的最小原型（Step 7，2026-12-09）。

只替换 B5_8 跟随器（Follower）的更新决策；其余一律沿用冻结的 B5_8_leanfix 源码（不复制、不修改，按路径导入）：
振幅见证、交叉授权、保序流及其相依见证与损失、水平证据公式、G2 评分授权（诊断/2612091358_评分授权解耦/decouple.py）。

一、B5_8 中跟随器决策影响什么
  F.update(level, u)：u_c = 1 时 m_c ← 本批批水平 l_c，否则不动；sd 的更新与 u 无关。
  m 的下游：(1) 骨干坐标 offset = m − clip(m, lo_b, hi_b)（只在 m 超出训练批水平的熟悉范围时非零）；
            (2) 水平证据 dl = relu(|窗口水平 − m| − z·sd)；(3) 交叉授权"批水平在正常带内"的判定；(4) 保序流在 x − offset 上学习。
  B5_8 原样：u = a（振幅见证判决）。

二、源域反事实效用目标（只用源域正常段；未来批只用于离线构造目标）
  源域序列按真实时间顺序切成不重叠的 256 窗批，起点相位取 {0, 64, 128, 192}（4 条轨迹，复用 B5_8 标定里步长 64 的约定）。
  沿每条轨迹用 B5_8 原规则（u = a）推进跟随器，得到每个决策时刻 t 的真实历史状态 F_t。对同一个 t、同一状态构造两个候选：
    Hold：m_h = F_t.m；     Update：m_u = l_t（本批批水平）。保序流取标定时的恒等初值，其他状态相同。
  在后续 H = 4 个批上做反事实评价（候选状态在这 H 批内冻结）：
    水平分量    ΔLev_c = mean_k [ (l_{t+k,c} − m_h,c)² − (l_{t+k,c} − m_u,c)² ] / sd0_c²         （逐通道，精确）
    重构分量    ΔRec_c = mean_k [ E(x_{t+k} − off(m_h)) − E(x_{t+k} − off(m_h ⊕ c←m_u,c)) ] / ρ
                E(·) = 冻结骨干在整批上的重构误差（对窗口、对全部通道平均），ρ = 训练段窗口重构误差的中位数。
                作用粒度：单通道干预 —— 只把通道 c 换成 Update，其余通道保持 Hold；误差对全部通道求和平均，
                因此通道 c 通过骨干跨通道耦合对其他通道误差的影响也计入 ΔRec_c。不是整批联合干预。
                off(m) = m − clip(m, lo_b, hi_b)：B5_8 原规则。两个候选的 offset 相同时 ΔRec_c 精确为 0，不做前向。
                PatchTST / iTransformer 内部窗口归一化对逐通道平移不变（诊断/2612091711_正常参照归一化/§1），
                ΔRec 在这两个骨干上理论上恒为 0（浮点误差除外）。
    效用        y_c = ΔLev_c + ΔRec_c（固定等权）；y > 0 表示 Update 优于 Hold。
  学习 / 留出：学习 = 训练段（D['train']，前 80%）；留出 = 验证段（D['val']，训练文件最后 20%，时间上紧接学习段）。

三、最小学习模块
  一个跨通道共享的两层 MLP（宽 32，SiLU），输入单个通道的决策特征，输出 symlog(y) 的预测 ŷ；决策 u_c = 1[ŷ_c > 0]。
  每个任务（数据集 × 骨干）在自己的源域训练段上训练一次，之后冻结；测试时不再训练，不读下一批。
  U1 特征（10 维，全部在本批打分之后、下一批到来之前合法可得）：
    (l − m)/sd，|l − m|/sd，(l − l_prev)/sd，log(sd/sd0)，振幅位置（本批对数振幅均值在有效区间中的相对位置），振幅判决 a，
    (l − 中心)/半宽 与 (m − 中心)/半宽（训练批水平熟悉范围），批内水平趋势（后 1/4 与前 1/4 窗口水平中位数之差 / sd），
    log(1 + 距上次更新的批数)。
  U2 = U1 + 2 维骨干响应：本批在单通道干预下的重构误差变化 [E(x − off(m_h ⊕ c←l_c)) − E(x − off(m_h))] / ρ，
    以及本批 Hold 状态的重构误差 E(x − off(m_h)) / ρ。前向走当前保序流（源域即恒等初值）。
  训练：输入按学习集均值 / 标准差标准化；目标 symlog(y)；MSE；Adam lr 1e-3、wd 1e-4；300 轮，批 1024；种子固定。
  这些常数事先固定，不在任何数据上挑选。

四、策略
  U0：u = a（B5_8 原样）；U1、U2：u = 1[ŷ > 0]；CU：u ≡ 1（恒放行）；CH：u ≡ 0（恒拒绝）。
  跟随器在标定（z 系数、验证分数）与测试中的每一次更新都使用同一策略。
"""
import math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/诊断/2612091358_评分授权解耦')
import decouple as DC          # noqa: E402  导入冻结的 B5_8_leanfix（bcore.method）与 G2 评分
M = DC.M
B, SEG, CHUNK = M.B, M.SEG, M.CHUNK

H = 4                          # 反事实评价的后续批数
PHASES = (0, 64, 128, 192)     # 源域轨迹起点相位
WIDTH, EPOCHS, LR, WD, BS = 32, 300, 1e-3, 1e-4, 1024
N_U1, N_U2 = 10, 12


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


class UtilityNet(nn.Module):
    def __init__(self, d_in, h=WIDTH):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.register_buffer('mu', torch.zeros(d_in)); self.register_buffer('sd', torch.ones(d_in))

    def forward(self, f):
        return self.net((f - self.mu) / self.sd).squeeze(-1)


class PolicyB58(M.B58):
    """B5_8 的 calibrate / adapt，逐字照抄，只把 F.update(batch_level(x), a) 换成 self._follow(F, x, w)。"""

    @torch.no_grad()
    def calibrate(self, val, train, log=print):
        dev = self.device
        tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
        sub = tr_pts[torch.linspace(0, len(tr_pts) - 1, min(len(tr_pts), 200000)).long()]
        self.flow = M.OrderPreservingFlow(torch.quantile(sub, 0.001, 0).to(dev), torch.quantile(sub, 0.999, 0).to(dev), M.FLOW_K).to(dev)
        self.flow_opt = torch.optim.Adam(self.flow.parameters(), lr=M.FLOW_LR)
        self.cw = M.DependenceWitness(tr_pts, dev)
        vv = val[torch.linspace(0, len(val) - 1, min(len(val), 8192)).long()].to(dev)
        self.cw_tau_w = torch.quantile(self.cw.residual(vv).mean(1), 0.99)
        tr_d, va_pts = tr_pts.to(dev), torch.cat([val[0, :-1], val[:, -1]]).float().to(dev)
        vt = M.log_amplitude(self._segs(tr_d, torch.arange(SEG - 1, len(tr_d), device=dev)))
        vv = M.log_amplitude(self._segs(va_pts, torch.arange(SEG - 1, len(va_pts), device=dev)))
        bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), 64)])
        Dv = torch.cat([bm(vt), bm(vv)])
        self.v_lo, self.v_hi = M._q(Dv, 1 - M.W_Q), M._q(Dv, M.W_Q)
        L = torch.stack([M.batch_level(train[i:i + B].to(dev)) for i in range(0, len(train) - B + 1, B)])
        self.lo_b, self.hi_b = torch.quantile(L, 0.005, 0), torch.quantile(L, 0.995, 0)
        hw = ((self.hi_b - self.lo_b) / 2).clamp_min(0.05)
        sd0 = torch.maximum(1.4826 * (L[1:] - L[:-1]).abs().median(0).values, 0.02 * hw)
        mk = lambda: M.Follower(L[-1], sd0)
        # ---- 新增：效用网络在源域训练段上训练（只有 U1 / U2）----
        self.sd0_ = sd0
        if self.policy in ('U1', 'U2'):
            self._fit_policy(train, val, sd0, tr_d, vt, va_pts, vv)
        self._begin_stream(tr_pts)
        vb = [val[i:i + B].to(dev) for i in range(0, len(val), B)]
        Wv = []
        for x in vb:
            Wv.append(self._witness(x)); self._push(x)
        hist_after_val = self.hist
        F = mk(); h = max(1, len(vb) // 2); R = []
        for i, x in enumerate(vb):
            if i >= h:
                R.append((M.window_level(x, self.tail) - F.m).abs() / F.sd)
            self._follow(F, x, Wv[i], record=False)                           # 原：F.update(batch_level(x), Wv[i]['a'])
        self.z = M._q(torch.cat(R), 0.99) if R else torch.full((self.n_var,), 3.0, device=dev)
        self.F = mk(); self._set_offset()
        vs = []
        for i, x in enumerate(vb):
            vs.append(self._evidence(x, Wv[i]))
            self._follow(self.F, x, Wv[i]); self._set_offset()                 # 原：self.F.update(batch_level(x), Wv[i]['a'])
        self._begin_stream(hist_after_val if self.test_contiguous else None)
        vs = torch.cat(vs); self.val_ch = vs.cpu().numpy()
        self.cal = dict(z_median=float(self.z.median()))
        log(f'[calib] z {self.cal["z_median"]:.2f}')
        return vs.mean(1).cpu().numpy()

    @torch.no_grad()
    def adapt(self, x):
        a = self._w['a']
        self._admit(x, self._w)
        self._follow(self.F, x, self._w)                                       # 原：self.F.update(batch_level(x), a)
        self._set_offset(); self._push(x); self.t += 1
        cr = self.cw.residual(x)
        wgt = (cr.mean(1, keepdim=True) <= self.cw_tau_w).float().expand(-1, cr.shape[1])
        self.log['learn_frac'].append(float(wgt.mean()))
        if wgt.sum() > 0:
            with torch.enable_grad():
                loss = (self._flow_err(x - self.offset) * wgt).sum() / wgt.sum()
                if torch.isfinite(loss):
                    self.flow_opt.zero_grad(); loss.backward(); self.flow_opt.step()
        self.log['a_mean'].append(float(a.mean())); self.log['offset_ch'].append(int((self.offset != 0).sum()))


class CAU(DC.Scored, PolicyB58):
    """评分 = G2（DC.Scored mode=2）；跟随器决策 = self.policy"""

    def __init__(self, *a, policy='U0', **k):
        super().__init__(*a, mode=2, **k)
        self.policy = policy
        self.dec = dict(val=[], test=[])
        self.timing = dict(target=0.0, train=0.0, decide=0.0, n_decide=0)
        self.src = {}
        self.net = None

    # ---------------- 坐标与骨干误差 ----------------
    def _off(self, m):
        return m - torch.minimum(torch.maximum(m, self.lo_b), self.hi_b)

    @torch.no_grad()
    def _err_total(self, xin):
        """整批重构误差（对窗口、对全部通道平均；走当前保序流）"""
        return torch.cat([self._flow_err(xin[i:i + CHUNK]) for i in range(0, xin.shape[0], CHUNK)]).mean()

    @torch.no_grad()
    def _single_channel_delta(self, xs, m_h, m_u):
        """单通道干预：对每个通道 c，[E(x − off(m_h ⊕ c←m_u)) − E(x − off(m_h))]，在 xs 各批上平均。offset 相同的通道精确为 0。"""
        oh, ou = self._off(m_h), self._off(m_u)
        d = torch.zeros(self.n_var, device=self.device)
        diff = torch.nonzero(oh != ou).flatten()
        if len(diff) == 0:
            return d, None
        base = [self._err_total(x - oh) for x in xs]
        for c in diff.tolist():
            o = oh.clone(); o[c] = ou[c]
            d[c] = torch.stack([self._err_total(x - o) - b for x, b in zip(xs, base)]).mean()
        return d, torch.stack(base).mean()

    # ---------------- 决策特征 ----------------
    def _features(self, F, x, w, lvl, with_resp):
        z0 = torch.zeros(self.n_var, device=self.device)
        sd = F.sd
        cen = (self.lo_b + self.hi_b) / 2; hw = ((self.hi_b - self.lo_b) / 2).clamp_min(0.05)
        vlo, vhi = w['vlo'], w['vhi']
        amp = (w['vm'] - (vlo + vhi) / 2) / ((vhi - vlo) / 2 + 1e-6)
        wl = M.window_level(x, self.tail); q = max(1, x.shape[0] // 4)
        trend = (wl[-q:].median(0).values - wl[:q].median(0).values) / sd
        age = getattr(F, 'age', z0)
        f = [(lvl - F.m) / sd, (lvl - F.m).abs() / sd, (lvl - F.prev) / sd if F.prev is not None else z0,
             torch.log(sd / self.sd0_), amp, w['a'], (lvl - cen) / hw, (F.m - cen) / hw, trend, torch.log1p(age)]
        if with_resp:
            d, base = self._single_channel_delta([x], F.m, lvl)
            if base is None:
                base = self._err_total(x - self._off(F.m))
            f += [d / self.rho, (base / self.rho).expand(self.n_var)]
        return symlog(torch.stack(f, -1).float())                                # (C, d)

    @torch.no_grad()
    def _follow(self, F, x, w, record=True):
        t0 = time.time()
        lvl = M.batch_level(x)
        yhat = None
        if self.policy == 'U0':
            u = w['a']
        elif self.policy == 'CU':
            u = torch.ones_like(w['a'])
        elif self.policy == 'CH':
            u = torch.zeros_like(w['a'])
        else:
            yhat = self.net(self._features(F, x, w, lvl, self.policy == 'U2'))
            u = (yhat > 0).float()
        if record:
            self.dec[self.phase].append(dict(u=u.cpu(), a=w['a'].cpu(), yhat=None if yhat is None else yhat.cpu(),
                                             lvl=lvl.cpu(), m=F.m.cpu(), sd=F.sd.cpu()))
        F.update(lvl, u)
        F.age = torch.where(u > 0, torch.zeros_like(u), getattr(F, 'age', torch.zeros_like(u)) + 1)
        torch.cuda.synchronize() if self.device.type == 'cuda' else None
        self.timing['decide'] += time.time() - t0; self.timing['n_decide'] += 1

    # ---------------- 源域数据集：反事实效用目标 ----------------
    @torch.no_grad()
    def _dataset(self, X, pts, vamp, sd0, with_resp):
        """X：(N, L, C) 源域窗口（CPU）；pts：对应逐点序列；vamp：pts 上以各点结尾的 64 点片段对数振幅 (len(pts)−63, C)。"""
        Lw = X.shape[1]
        feats, ys, dlev, drec, acts = [], [], [], [], []
        for ph in PHASES:
            starts = list(range(ph, len(X) - B + 1, B))
            if len(starts) < H + 2:
                continue
            xb = [X[s:s + B].to(self.device) for s in starts]
            lv = [M.batch_level(x) for x in xb]
            ws = []
            for s in starts:
                ends = torch.arange(s, s + B, device=self.device) + Lw - 1
                ends = ends[ends >= SEG - 1]
                vm = vamp[ends - (SEG - 1)].mean(0)
                ws.append(dict(vm=vm, a=((vm >= self.v_lo) & (vm <= self.v_hi)).float(), vlo=self.v_lo, vhi=self.v_hi))
            F = M.Follower(lv[0], sd0); F.update(lv[0], torch.ones_like(lv[0])); F.age = torch.zeros_like(lv[0])
            for t in range(1, len(xb) - H):
                f = self._features(F, xb[t], ws[t], lv[t], with_resp)
                m_h, m_u = F.m.clone(), lv[t]
                fut = torch.stack(lv[t + 1:t + 1 + H])
                dl = (((fut - m_h) ** 2 - (fut - m_u) ** 2) / sd0 ** 2).mean(0)
                t1 = time.time()
                d, _ = self._single_channel_delta(xb[t + 1:t + 1 + H], m_h, m_u)
                dr = -d / self.rho                                              # Hold 误差 − Update 误差
                feats.append(f); dlev.append(dl); drec.append(dr); ys.append(dl + dr); acts.append(ws[t]['a'])
                F.update(lv[t], ws[t]['a'])                                     # 行为策略 = B5_8 原规则
                F.age = torch.where(ws[t]['a'] > 0, torch.zeros_like(F.age), F.age + 1)
        cat = lambda z: torch.cat(z) if z[0].dim() == 2 else torch.cat([u.flatten() for u in z])
        return dict(f=torch.cat(feats), y=cat(ys), dlev=cat(dlev), drec=cat(drec), a=cat(acts),
                    n_dec=len(feats))

    def _fit_policy(self, train, val, sd0, tr_d, vt, va_pts, vv):
        dev = self.device
        with_resp = self.policy == 'U2'
        g = torch.Generator().manual_seed(self.seed)
        # ρ：训练段窗口重构误差中位数（恒等保序流、零 offset）
        idx = torch.linspace(0, len(train) - 1, min(len(train), 8192)).long()
        with torch.no_grad():
            e = torch.cat([self._flow_err(train[idx[i:i + CHUNK]].to(dev)).mean(1) for i in range(0, len(idx), CHUNK)])
        self.rho = e.median().clamp_min(1e-8)
        t0 = time.time()
        Dl = self._dataset(train, tr_d, vt, sd0, with_resp)
        Dh = self._dataset(val, va_pts, vv, sd0, with_resp)
        self.timing['target'] = time.time() - t0
        d_in = N_U2 if with_resp else N_U1
        torch.manual_seed(self.seed)
        net = UtilityNet(d_in).to(dev)
        X, Y = Dl['f'], symlog(Dl['y'].float())
        net.mu.copy_(X.mean(0)); net.sd.copy_(X.std(0).clamp_min(1e-6))
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        t0 = time.time()
        with torch.enable_grad():
            for ep in range(EPOCHS):
                perm = torch.randperm(len(X), generator=g).to(dev)
                for i in range(0, len(X), BS):
                    j = perm[i:i + BS]
                    loss = ((net(X[j]) - Y[j]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
        self.timing['train'] = time.time() - t0
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.n_params = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            self.src = dict(learn=self._src_report(Dl, net(Dl['f'])), holdout=self._src_report(Dh, net(Dh['f'])),
                            n_learn=int(len(Dl['y'])), n_holdout=int(len(Dh['y'])), n_dec_learn=Dl['n_dec'], n_dec_holdout=Dh['n_dec'],
                            d_in=d_in, n_params=self.n_params, rho=float(self.rho))
        self.src_raw = {k: {kk: (vv_.cpu() if torch.is_tensor(vv_) else vv_) for kk, vv_ in D.items()} | dict(yhat=net(D['f']).cpu())
                        for k, D in (('learn', Dl), ('holdout', Dh))}

    @staticmethod
    def _src_report(D, yhat):
        y = D['y'].double(); u = (yhat > 0).double()
        from scipy.stats import spearmanr
        r = dict(pos_frac=float((y > 0).double().mean()), zero_frac=float((y == 0).double().mean()),
                 y_q=[float(v) for v in torch.quantile(y.cpu(), torch.tensor([.05, .25, .5, .75, .95], dtype=torch.float64))],
                 drec_nonzero_frac=float((D['drec'] != 0).double().mean()),
                 drec_abs_share=float(D['drec'].abs().double().sum() / (D['drec'].abs().double().sum() + D['dlev'].abs().double().sum() + 1e-30)),
                 a_frac=float(D['a'].double().mean()),
                 update_frac=float(u.mean()), sign_acc=float(((y > 0).double() == u).double().mean()),
                 spearman=float(spearmanr(yhat.cpu().numpy(), y.cpu().numpy()).correlation),
                 util_policy=float((y * u).mean()), util_always_update=float(y.mean()), util_always_hold=0.0,
                 util_behaviour_a=float((y * D['a'].double()).mean()), util_oracle=float(y.clamp_min(0).mean()))
        best_c = max(r['util_always_update'], 0.0)
        r['gain_over_best_const'] = (r['util_policy'] - best_c) / (r['util_oracle'] - best_c + 1e-30)
        return r


def run_task(ds, ent, bb, policy, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    R = DC.R
    D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
    f = R.build_backbone(bb, ds, ent, seed, R.PD.NVAR[ds], R.PD.WIN, dev)
    m = CAU(f, R.PD.NVAR[ds], dev, seed, key=f'{ds}_{ent}', test_contiguous=R.PD.test_continues_train(ds, ent), policy=policy)
    t0 = time.time()
    val = m.calibrate(D['val'], D['train'], log=lambda *_: None)
    t_cal = time.time() - t0
    s = []
    t0 = time.time()
    for i in range(0, len(D['test']), B):
        x = D['test'][i:i + B].to(dev)
        s.append(m.score(x).cpu()); m.adapt(x)
    m.timing.update(calibrate=t_cal, test=time.time() - t0)
    return torch.cat(s).numpy(), val, D['test_labels'], m
