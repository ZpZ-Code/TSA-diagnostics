"""任务二～四：源域状态模拟、训练 / 验证连续性、时间切分与泄漏的审计（只用源域数据，CPU，不跑骨干、不用任何测试标签）。

  python audit_state.py            → 本目录 审计_状态与时间切分.csv（长表：数据集, 窗长, 项目, 量, 值）
另读取 Step 5 的 B5_8+G2 在线原始导出（results/atten_2612091505/raw，测试流逐批的振幅与有效区间）统计测试期静态 / 动态授权差异，
读取 Step 7 的源域效用样本（results/A1/B5_9_cau/raw/U1|U2）做时间区块自助法。

对每个（数据集, 窗长组）—— 窗长 10 = MLP / TimesNet，窗长 100 = PatchTST / iTransformer；源域轨迹与骨干无关，只与窗长有关：
  1. 按 B5_8 calibrate 的代码精确重建 v_lo / v_hi（训练+验证，B5_9 实际所用）与仅训练段版本；lo_b、hi_b、sd0；
     z_B58（calibrate 原样：验证段后半、u = a）与 z_train（只用训练段：跟随器从训练第一批出发、训练段后半）。
     z_B58 的重建与 B5_8 正式结果 result.json 中的 z_median 比对。
  2. 源域轨迹（4 个相位）三种推进方式：
       S   = B5_9 原样：静态区间 [v_lo, v_hi]，F.update(l, a)；
       D_z = B5_8 测试期 adapt 的顺序：先用 (区间 ∪ vadm) 判 a → _admit（批水平在 m ± z·sd 内的通道把本批对数振幅并入 vadm）
             → F.update(l, a)；vadm 沿轨迹累积。z 取 z_B58 或 z_train。
     比较每批授权 a、决策前状态 m、水平效用目标 ΔLev 的符号。
  3. 留出段（验证段）初始化：A = B5_9 原样（Follower(验证第一批水平) 并强制更新一次）；B = 从同相位训练轨迹的最终状态连续推进
     （m、sd、prev、inn、age、vadm 全部继承）；比较状态、10 维 U1 特征、ΔLev 符号，以及状态收敛所需的批数。
  4. 时间切分：相位重叠、窗口复用、独立区块数；学习 / 留出的原始点重叠与相邻；v_lo / v_hi 改用仅训练段后 a 与振幅特征的变化。
  5. 留出成绩的时间区块自助法（区块 = 5 批 = 1280 窗，所有相位中落在同一区块的决策一起抽取，2000 次）。
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
T = '/data/datasets/zpz/warehouse/TSA'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{T}/诊断/2612091358_评分授权解耦')
import decouple as DC   # noqa: E402
M, R = DC.M, DC.R
LA = DC._orig_log_amplitude
B, SEG, SK = M.B, M.SEG, M.SK
H, PHASES = 4, (0, 64, 128, 192)
TASKS = [('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'), ('GECCO', 'GECCO'), ('PUMP', 'PUMP')]
GROUP = {10: ('MLP', 'TIMESNET'), 100: ('PATCHTST', 'ITRANSFORMER')}
NAMES = ['(l−m)/sd', '|l−m|/sd', '(l−prev)/sd', 'log(sd/sd0)', '振幅位置', 'a', 'l 位置', 'm 位置', '批内趋势', 'log(1+age)']


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def clone(F):
    G = M.Follower(F.m, F.sd0)
    G.inn, G.prev, G.sd = [i.clone() for i in F.inn], None if F.prev is None else F.prev.clone(), F.sd.clone()
    G.age = F.age.clone()
    return G


class Src:
    """一个（数据集, 窗长）的源域：窗口、全序列逐点对数振幅、B5_8 标定统计量"""

    def __init__(self, ds, ent, w):
        self.ds, self.w = ds, w
        D = R.PD.load_entity(ds, ent, w)
        self.tr, self.va = D['train'], D['val']
        self.tail = 0 if w == 10 else 10
        tr_pts = torch.cat([self.tr[0, :-1], self.tr[:, -1]]).float()
        va_pts = torch.cat([self.va[0, :-1], self.va[:, -1]]).float()
        ctx = 0 if w == 10 else w - 10                                   # 窗长 100 的验证窗口前 90 点是训练段尾部
        assert torch.equal(va_pts[:ctx], tr_pts[len(tr_pts) - ctx:]) if ctx else True
        self.ntr = len(tr_pts)
        S = torch.cat([tr_pts, va_pts[ctx:]])                              # 源域全序列（训练 + 验证，真实时间顺序）
        self.vS = LA(S[torch.arange(SEG - 1, len(S))[:, None] - torch.arange(SEG - 1, -1, -1)[None]])   # 以各点结尾的片段
        # B5_8 calibrate 原样：vt 在训练逐点序列上，vv 在验证窗口逐点序列（含 90 点上下文）上，各自步长 64 取批均值
        vt = self.vS[:self.ntr - (SEG - 1)]
        vv = self.vS[self.ntr - ctx:] if ctx else self.vS[self.ntr:]
        bm = lambda u: torch.stack([u[i:i + B].mean(0) for i in range(0, max(1, len(u) - B + 1), 64)])
        Dv = torch.cat([bm(vt), bm(vv)])
        self.v_lo, self.v_hi = M._q(Dv, 1 - M.W_Q), M._q(Dv, M.W_Q)                       # B5_9 实际所用（训练 + 验证）
        self.v_lo_t, self.v_hi_t = M._q(bm(vt), 1 - M.W_Q), M._q(bm(vt), M.W_Q)            # 仅训练段
        L = torch.stack([M.batch_level(self.tr[i:i + B]) for i in range(0, len(self.tr) - B + 1, B)])
        self.L = L
        self.lo_b, self.hi_b = torch.quantile(L, 0.005, 0), torch.quantile(L, 0.995, 0)
        hw = ((self.hi_b - self.lo_b) / 2).clamp_min(0.05)
        self.sd0 = torch.maximum(1.4826 * (L[1:] - L[:-1]).abs().median(0).values, 0.02 * hw)
        self.cen, self.hw = (self.lo_b + self.hi_b) / 2, hw

    def ends(self, seg, j):
        """窗口 j 的末点在全序列中的下标"""
        return j + self.w - 1 if seg == 'tr' else self.ntr + j + 9

    def vm(self, seg, s, b5_9=True):
        """一批（窗口 s..s+B）的对数振幅均值。b5_9=True：B5_9 _dataset 的有效片段规则（只在本段逐点序列内凑满 64 点）"""
        j = torch.arange(s, s + B)
        e = self.ends(seg, j)
        if b5_9:
            own = j + self.w - 1 if (seg == 'tr' or self.w == 100) else j + 9      # 在本段逐点序列中的末点下标
            e = e[own >= SEG - 1]
        return self.vS[e - (SEG - 1)].mean(0)

    def phase(self, seg, ph):
        X = self.tr if seg == 'tr' else self.va
        st = list(range(ph, len(X) - B + 1, B))
        return dict(st=st, lv=[M.batch_level(X[s:s + B]) for s in st], vm=[self.vm(seg, s) for s in st],
                    wl=[M.window_level(X[s:s + B], self.tail) for s in st])

    # ---------- z ----------
    def z_b58(self):
        """B5_8 calibrate 原样：验证段批（步长 256，含末尾不满批），振幅片段带训练段历史，F = Follower(L[-1], sd0)，后半统计"""
        vb = list(range(0, len(self.va), B)); h = max(1, len(vb) // 2); F = M.Follower(self.L[-1], self.sd0); Rr = []
        for i, s in enumerate(vb):
            x = self.va[s:s + B]
            e = self.ends('va', torch.arange(s, s + len(x)))
            vm = self.vS[e - (SEG - 1)].mean(0); a = ((vm >= self.v_lo) & (vm <= self.v_hi)).float()
            if i >= h:
                Rr.append((M.window_level(x, self.tail) - F.m).abs() / F.sd)
            F.update(M.batch_level(x), a)
        return M._q(torch.cat(Rr), 0.99)

    def z_train(self):
        """只用训练段：训练批（步长 256），F = Follower(L[0], sd0)，训练段后半统计，区间用仅训练段 [v_lo_t, v_hi_t]"""
        tb = list(range(0, len(self.tr) - B + 1, B)); h = len(tb) // 2; F = M.Follower(self.L[0], self.sd0); Rr = []
        for i, s in enumerate(tb):
            x = self.tr[s:s + B]
            vm = self.vm('tr', s, b5_9=False); a = ((vm >= self.v_lo_t) & (vm <= self.v_hi_t)).float()
            if i >= h:
                Rr.append((M.window_level(x, self.tail) - F.m).abs() / F.sd)
            F.update(M.batch_level(x), a)
        return M._q(torch.cat(Rr), 0.99)

    # ---------- 轨迹 ----------
    def roll(self, P, mode, z=None, F0=None, vadm0=None, lo=None, hi=None):
        """mode 'S'：静态授权；'D'：B5_8 adapt 顺序（区间 ∪ vadm → _admit → F.update）。F0 为 None 时按 B5_9 初始化。
        返回逐决策记录与推进完全部批之后的最终状态。"""
        lo = self.v_lo if lo is None else lo; hi = self.v_hi if hi is None else hi
        lv, vmL, wl = P['lv'], P['vm'], P['wl']
        vadm = vadm0
        if F0 is None:
            F = M.Follower(lv[0], self.sd0); F.update(lv[0], torch.ones_like(lv[0])); F.age = torch.zeros_like(lv[0]); t0 = 1
        else:
            F = clone(F0); t0 = 0
        rec = dict(a=[], m=[], sd=[], age=[], inn=[], prev=[], f=[], dlev=[], t=[])
        for t in range(t0, len(lv)):
            vlo, vhi = (lo, hi) if vadm is None else (torch.minimum(lo, vadm[0]), torch.maximum(hi, vadm[1]))
            a = ((vmL[t] >= vlo) & (vmL[t] <= vhi)).float()
            if 1 <= t < len(lv) - H:                                             # B5_9 的决策时刻
                q = max(1, B // 4); trend = (wl[t][-q:].median(0).values - wl[t][:q].median(0).values) / F.sd
                amp = (vmL[t] - (vlo + vhi) / 2) / ((vhi - vlo) / 2 + 1e-6)
                z0 = torch.zeros_like(F.m)
                f = torch.stack([(lv[t] - F.m) / F.sd, (lv[t] - F.m).abs() / F.sd, (lv[t] - F.prev) / F.sd if F.prev is not None else z0,
                                 torch.log(F.sd / self.sd0), amp, a, (lv[t] - self.cen) / self.hw, (F.m - self.cen) / self.hw, trend, torch.log1p(F.age)], -1)
                fut = torch.stack(lv[t + 1:t + 1 + H])
                rec['f'].append(symlog(f)); rec['dlev'].append((((fut - F.m) ** 2 - (fut - lv[t]) ** 2) / self.sd0 ** 2).mean(0))
                rec['a'].append(a); rec['m'].append(F.m.clone()); rec['sd'].append(F.sd.clone()); rec['age'].append(F.age.clone())
                rec['inn'].append(len(F.inn)); rec['prev'].append(F.prev.clone() if F.prev is not None else torch.full_like(F.m, float('nan'))); rec['t'].append(t)
            if mode == 'D':                                                      # _admit：用更新前的 m、sd
                inside = (lv[t] - F.m).abs() <= z * F.sd
                if inside.any():
                    if vadm is None:
                        vadm = (torch.where(inside, vmL[t], lo), torch.where(inside, vmL[t], hi))
                    else:
                        vadm = (torch.where(inside, torch.minimum(vadm[0], vmL[t]), vadm[0]), torch.where(inside, torch.maximum(vadm[1], vmL[t]), vadm[1]))
            F.update(lv[t], a); F.age = torch.where(a > 0, torch.zeros_like(F.age), F.age + 1)
        out = {k: (torch.stack(v) if v and torch.is_tensor(v[0]) else np.array(v)) for k, v in rec.items()}
        return out, F, vadm


def run(cfg):
    (ds, ent), w = cfg
    S = Src(ds, ent, w)
    rows = []
    add = lambda item, k, v: rows.append(dict(数据集=ds, 窗长=w, 项目=item, 量=k, 值=float(v) if v is not None else np.nan))
    # ---- 标定统计量与 z ----
    zb, zt = S.z_b58(), S.z_train()
    add('z', 'z_B58 通道中位数（验证段，B5_8 原样）', zb.median()); add('z', 'z_train 通道中位数（仅训练段）', zt.median())
    ok = zb > 0
    add('z', 'z_train / z_B58 通道中位数（z_B58>0 的通道）', (zt[ok] / zb[ok]).median())
    for bb in GROUP[w]:
        f = f'{T}/results/A1/B5_8_leanfix/{ds}/{bb}/seed0/{ent}/alpha1.0/B5_8/result.json'
        if os.path.isfile(f):
            add('z', f'B5_8 正式结果 z_median（{bb}）', json.load(open(f))['calib']['z_median'])
    pw = (S.v_hi - S.v_lo) > 0
    add('区间', 'v_lo/v_hi 仅训练段 vs 训练+验证：宽度比 通道中位数（宽度>0 的通道）', ((S.v_hi_t - S.v_lo_t) / (S.v_hi - S.v_lo))[pw].median())
    add('区间', '区间宽度为 0 的通道比例（对数振幅被下限截断的平坦通道）', (~pw).float().mean())
    add('区间', 'v_lo/v_hi 仅训练段 与 训练+验证 不同的通道比例', ((S.v_lo_t != S.v_lo) | (S.v_hi_t != S.v_hi)).float().mean())
    # ---- 轨迹 ----
    agg = {}
    for ph in PHASES:
        Ptr, Pva = S.phase('tr', ph), S.phase('va', ph)
        rS, FS, _ = S.roll(Ptr, 'S')
        rDb, FDb, vDb = S.roll(Ptr, 'D', z=zb)
        rDt, FDt, vDt = S.roll(Ptr, 'D', z=zt)
        rSt, _, _ = S.roll(Ptr, 'S', lo=S.v_lo_t, hi=S.v_hi_t)
        # 留出：A = B5_9 原样；B = 从训练轨迹连续（静态 / 动态各自继承）
        hA, _, _ = S.roll(Pva, 'S')
        hB, _, _ = S.roll(Pva, 'S', F0=FS)
        hDB, _, _ = S.roll(Pva, 'D', z=zb, F0=FDb, vadm0=vDb)
        hAt, _, _ = S.roll(Pva, 'S', lo=S.v_lo_t, hi=S.v_hi_t)
        for k, v in dict(rS=rS, rDb=rDb, rDt=rDt, rSt=rSt, hA=hA, hB=hB, hDB=hDB, hAt=hAt).items():
            agg.setdefault(k, []).append(v)
        for k, v in dict(vDb=vDb, vDt=vDt).items():
            agg.setdefault(k, []).append(v)
        agg.setdefault('n_tr', []).append(len(Ptr['st'])); agg.setdefault('n_va', []).append(len(Pva['st']))
    cat = lambda k, f: torch.cat([r[f] for r in agg[k]]) if torch.is_tensor(agg[k][0][f]) else np.concatenate([r[f] for r in agg[k]])
    sgn = lambda x: torch.sign(x)
    for seg, (s0, d0, d1) in dict(学习段=('rS', 'rDb', 'rDt'), ).items():
        aS, aD, aDt = cat(s0, 'a'), cat(d0, 'a'), cat(d1, 'a')
        add('静态vs动态授权', f'{seg} 静态授权 a=0 比例', 1 - aS.mean())
        add('静态vs动态授权', f'{seg} 动态授权(z_B58) a=0 比例', 1 - aD.mean())
        add('静态vs动态授权', f'{seg} 授权差异率（通道×批，z_B58）', (aS != aD).float().mean())
        add('静态vs动态授权', f'{seg} 授权差异率（通道×批，z_train）', (aS != aDt).float().mean())
        add('静态vs动态授权', f'{seg} 有任一通道授权不同的批比例（z_B58）', (aS != aD).any(1).float().mean())
        mS, mD = cat(s0, 'm'), cat(d0, 'm')
        dm = ((mS - mD).abs() / S.sd0)
        add('静态vs动态授权', f'{seg} 决策前 m 不同的比例（z_B58）', (dm > 0).float().mean())
        add('静态vs动态授权', f'{seg} |Δm|/sd0 最大值（z_B58）', dm.max())
        yS, yD = cat(s0, 'dlev'), cat(d0, 'dlev')
        nz = (yS != 0) | (yD != 0)
        add('静态vs动态授权', f'{seg} ΔLev 符号不同的比例（y≠0，z_B58）', (sgn(yS) != sgn(yD))[nz].float().mean())
        fS, fD = cat(s0, 'f'), cat(d0, 'f')
        add('静态vs动态授权', f'{seg} 特征（10 维）任一维不同的样本比例（z_B58）', ((fS - fD).abs().amax(-1) > 1e-6).float().mean())
        for i, n in enumerate(NAMES):
            add('静态vs动态授权', f'{seg} 特征 {n} 不同的比例（z_B58）', ((fS[..., i] - fD[..., i]).abs() > 1e-6).float().mean())
        add('静态vs动态授权', f'{seg} 振幅位置特征 |差| 中位数（不同的样本内，symlog 后）', (fS[..., 4] - fD[..., 4]).abs()[(fS[..., 4] - fD[..., 4]).abs() > 1e-6].median() if ((fS[..., 4] - fD[..., 4]).abs() > 1e-6).any() else 0.0)
    for k, z in (('vDb', 'z_B58'), ('vDt', 'z_train')):
        pw = (S.v_hi - S.v_lo) > 0
        wid = [((torch.maximum(S.v_hi, v[1]) - torch.minimum(S.v_lo, v[0])) / (S.v_hi - S.v_lo))[pw] for v in agg[k] if v is not None]
        add('静态vs动态授权', f'训练段末 vadm 扩宽后区间 / 原区间 宽度比 通道中位数（{z}，4 相位平均）', torch.stack(wid).median(1).values.mean() if wid else 1.0)
        add('静态vs动态授权', f'训练段末 区间被扩宽的通道比例（{z}，4 相位平均）', torch.stack([(x > 1 + 1e-9).float().mean() for x in wid]).mean() if wid else 0.0)
    # 留出段：动态授权
    aA, aB, aDB = cat('hA', 'a'), cat('hB', 'a'), cat('hDB', 'a')
    add('静态vs动态授权', '留出段 静态授权 a=0 比例', 1 - aA.mean()); add('静态vs动态授权', '留出段 动态授权(连续, z_B58) a=0 比例', 1 - aDB.mean())
    add('静态vs动态授权', '留出段 授权差异率（静态连续 vs 动态连续）', (aB != aDB).float().mean())
    # 初始化 A vs B
    for f in ('m', 'sd', 'age'):
        x, y = cat('hA', f), cat('hB', f)
        add('留出初始化A vs B', f'{f} 不同的比例（通道×决策）', ((x - y).abs() > 1e-9).float().mean())
    tA = cat('hA', 't')
    first = (tA == 1)
    for f in ('m', 'sd', 'age'):
        x, y = cat('hA', f), cat('hB', f)
        add('留出初始化A vs B', f'第一个决策时刻 {f} 不同的比例', ((x - y).abs() > 1e-9)[torch.from_numpy(first)].float().mean())
    innA, innB = cat('hA', 'inn'), cat('hB', 'inn')
    add('留出初始化A vs B', '第一个决策时刻 inn 长度 A / B', float(innA[first].mean())); add('留出初始化A vs B', '第一个决策时刻 inn 长度 B', float(innB[first].mean()))
    conv = []
    for rA, rB in zip(agg['hA'], agg['hB']):
        same = (((rA['m'] - rB['m']).abs() < 1e-9) & ((rA['sd'] - rB['sd']).abs() < 1e-9) & ((rA['age'] - rB['age']).abs() < 1e-9)).all(1)
        idx = torch.nonzero(~same).flatten()
        conv.append(int(idx.max()) + 1 if len(idx) else 0)
    add('留出初始化A vs B', 'm/sd/age 全部一致前的决策数（4 相位平均）', np.mean(conv))
    add('留出初始化A vs B', '留出决策数（4 相位合计）', len(tA))
    fA, fB = cat('hA', 'f'), cat('hB', 'f')
    for i, n in enumerate(NAMES):
        add('留出初始化A vs B', f'特征 {n} 不同的比例', ((fA[..., i] - fB[..., i]).abs() > 1e-6).float().mean())
    yA, yB = cat('hA', 'dlev'), cat('hB', 'dlev'); nz = (yA != 0) | (yB != 0)
    add('留出初始化A vs B', 'ΔLev 符号不同的比例（y≠0）', (sgn(yA) != sgn(yB))[nz].float().mean())
    add('留出初始化A vs B', 'ΔLev 不同的比例', ((yA - yB).abs() > 1e-9).float().mean())
    # 仅训练段区间对 a 与振幅特征的影响
    for seg, (k0, k1) in dict(学习段=('rS', 'rSt'), 留出段=('hA', 'hAt')).items():
        a0, a1 = cat(k0, 'a'), cat(k1, 'a')
        add('区间泄漏', f'{seg} 改用仅训练段区间后 a 改变的比例', (a0 != a1).float().mean())
        add('区间泄漏', f'{seg} 仅训练段区间下 a=0 比例', 1 - a1.mean())
        add('区间泄漏', f'{seg} 振幅位置特征 |差| 中位数（symlog 后）', (cat(k0, 'f')[..., 4] - cat(k1, 'f')[..., 4]).abs().median())
    # ---- 时间切分 ----
    Ntr, Nva = len(S.tr), len(S.va)
    add('时间切分', '学习段窗口数', Ntr); add('时间切分', '留出段窗口数', Nva)
    ntr, nva = np.array(agg['n_tr']), np.array(agg['n_va'])
    add('时间切分', '学习段决策数（4 相位合计）', (ntr - H - 1).sum()); add('时间切分', '学习段决策数（单相位 = 不重叠批）', ntr[0] - H - 1)
    add('时间切分', '留出段决策数（4 相位合计）', (nva - H - 1).sum()); add('时间切分', '留出段决策数（单相位）', nva[0] - H - 1)
    add('时间切分', '学习段独立时间区块数（5 批 = 1280 窗）', Ntr // (5 * B)); add('时间切分', '留出段独立时间区块数（5 批）', Nva // (5 * B))
    cur, fut = np.zeros(Ntr), np.zeros(Ntr)
    for ph, n in zip(PHASES, ntr):
        for t in range(1, n - H):
            cur[ph + t * B: ph + (t + 1) * B] += 1; fut[ph + (t + 1) * B: ph + (t + 1 + H) * B] += 1
    m_ = cur > 0
    add('时间切分', '学习段：每个窗口作为"当前批"出现的次数（均值，出现过的窗口）', cur[m_].mean())
    add('时间切分', '学习段：每个窗口进入"未来 H 批目标"的次数（均值）', fut[fut > 0].mean())
    add('时间切分', '相邻相位当前批的窗口重叠率', (B - 64) / B)
    add('时间切分', '学习 / 留出 决策批之间共享原始点的窗口数', 0)
    add('时间切分', '留出段窗口含训练段上下文点的数量（只在验证第一批 / 初始化批中）', 0 if w == 10 else min(90, Nva))
    add('时间切分', '学习段最后目标与留出段第一特征之间的间隔（窗）', 0)
    # ---- 留出成绩的时间区块自助法 ----
    rng = np.random.default_rng(0)
    for bb in GROUP[w]:
        for pol in ('U1', 'U2'):
            f = f'{T}/results/A1/B5_9_cau/raw/{pol}/{ds}_{ent}_{bb}.pt'
            if not os.path.isfile(f):
                continue
            Dh = torch.load(f, weights_only=False)['src_raw']['holdout']
            y, yh = Dh['y'].double().numpy(), Dh['yhat'].double().numpy(); C = len(S.v_lo)
            blk = np.concatenate([np.repeat([(ph + t * B) // (5 * B) for t in range(1, n - H)], C) for ph, n in zip(PHASES, nva)])
            assert len(blk) == len(y), (len(blk), len(y))
            nz = y != 0; y, yh, blk = y[nz], yh[nz], blk[nz]
            ub = np.unique(blk); idx = {b: np.where(blk == b)[0] for b in ub}

            def stat(ii):
                yy, pp = y[ii], yh[ii] > 0
                return (pp == (yy > 0)).mean() - max((yy > 0).mean(), (yy < 0).mean())
            pt = stat(np.arange(len(y)))
            bs = [stat(np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])) for _ in range(2000)]
            add('留出区块自助', f'{bb} {pol} 符号准确率 − 最佳常量（点估计）', pt)
            add('留出区块自助', f'{bb} {pol} 95% 下限', np.quantile(bs, 0.025)); add('留出区块自助', f'{bb} {pol} 95% 上限', np.quantile(bs, 0.975))
            add('留出区块自助', f'{bb} {pol} 区块数', len(ub))
    print(ds, w, flush=True)
    return rows


def test_stream():
    """测试期（B5_8+G2 在线轨迹，Step 5 导出）：静态区间 vs 实际动态区间下的授权差异"""
    rows = []
    for f in sorted(glob.glob(f'{T}/results/atten_2612091505/raw/*.pt')):
        name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]
        rec = torch.load(f, weights_only=False)['rec']['test']
        lo, hi = rec[0]['vlo'], rec[0]['vhi']                             # 第一批测试时 vadm 尚未建立：= 原区间
        aD = torch.stack([b['a'] for b in rec]); vm = torch.stack([b['amps'].mean(0) for b in rec])
        aS = ((vm >= lo) & (vm <= hi)).float()
        wid = ((rec[-1]['vhi'] - rec[-1]['vlo']) / (hi - lo))[(hi - lo) > 0]
        for k, v in {'测试期 动态授权 a=0 比例': 1 - aD.mean(), '测试期 静态区间下 a=0 比例': 1 - aS.mean(),
                     '测试期 授权差异率（通道×批）': (aS != aD).float().mean(), '测试期 有任一通道授权不同的批比例': (aS != aD).any(1).float().mean(),
                     '测试期末 区间宽度比 通道中位数': wid.median(), '测试期末 被扩宽的通道比例': (wid > 1 + 1e-9).float().mean()}.items():
            rows.append(dict(数据集=ds, 窗长=10 if bb in ('MLP', 'TIMESNET') else 100, 项目=f'测试期授权（B5_8+G2 轨迹，{bb}）', 量=k, 值=float(v)))
    return rows


if __name__ == '__main__':
    cfgs = [(t, w) for t in TASKS for w in (10, 100)]
    with Pool(5) as p:
        res = p.map(run, cfgs)
    rows = [r for x in res for r in x] + test_stream()
    pd.DataFrame(rows).to_csv(f'{HERE}/审计_状态与时间切分.csv', index=False)
    print('rows', len(rows))
