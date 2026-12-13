"""Step 24 条件重构投影：在冻结的 B5_20_k1b 上挂只读记录器（不改源码、不改任何适配轨迹），同一次运行内同时得到五种评分。
  python cproj.py <ds> <实体> <骨干> --seed <s>      （TimesNet 经 benchmark/code/strict_tn.py 包装）
输出 runs/<ds>/<骨干>/seed<s>/<实体>.npz 与 .json（现场集另存各分支逐通道分数 ch*）

记号（逐窗口、逐通道，在骨干有效时间范围上；MLP/TimesNet 整窗 10 点，PatchTST/iTransformer 最后 10 点）：
  q   = (T x − f(T x)) / M'(x − o)        带符号残差（局部斜率度量，原始单位），R = mean(q²)
  q̄   = mean(q)，w = mean(x)（= 水平见证的窗口水平），v = w − q̄（局部线性化重构 x̂ = x − q 的水平）
  C   = ℝ（ã = 1）或 [m − z·sd, m + z·sd]（ã = 0）；全部取打分前的状态（score 阶段本来就只读）
  S_CP = mean((q − q̄)²) + (w − Π_C(v))²
五种评分（窗口分数 = 通道平均，与 B5_20 相同）：
  C0 = R；C1 = R + E（冻结方法本身，E = (1 − ã)·dl²）；C2 = S_CP；D0 = E；D1 = NoTTA + E（NoTTA = 恒等坐标下的骨干残差 mean((f(x) − x)²)，
  与 results/NoTTA（TimesNet 为 results/strict_tn/NoTTA）的分数逐值核对，见 json 的 notta_vs_results）
数学与实现核验（json 的 checks）：
  P1 ã = 1 时 S_CP = R；P2 v ∈ C 时 S_CP = R；P3 把 q 换成 q − q̄（q̄ = 0）时 S_CP = R_c + E；P4 S_CP ≥ E（相对误差）；
  P5 显式投影 x̂* = x̂ + (Π_C(v) − v)·1 的 mean((x − x̂*)²) 与闭式一致；P6 mean(q²) 与冻结代码的 R 一致；
  P7 每批记录前后在线状态（跟随器、offset、保序流参数与 Adam 状态、振幅区间、历史、回退授权）逐位相同。
"""
import argparse, json, os, sys, time

import numpy as np
import torch

T = '/data/datasets/zpz/warehouse/TSA'; V = f'{T}/baselines/A1/B5_20_k1b'; HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）
sys.path.insert(0, V)
import run as R20                                    # noqa: E402  冻结版本的入口（build / run），只读
from core import scorer as SC, model as MD            # noqa: E402
from core.config import CHUNK                         # noqa: E402

PH = {'rec': None}                                    # 当前记录目标：验证流 / 测试流
CHK = dict(P1=0.0, P2=0.0, P3=0.0, P4=0.0, P5=0.0, P6=0.0, P7_batches=0, P7_changed=0, n_units=0)
REC = {'val': [], 'test': []}


def _tensors(st):
    out = [st.offset, st.hist, st.follower.m, st.follower.sd, st.follower.prev] + list(st.follower.inn)
    out += [st.vadm_lo, st.vadm_hi, st.prev_auth] + [p.detach() for p in st.flow.state_dict().values()]
    for s in st.opt.state.values():
        out += [v for v in s.values() if torch.is_tensor(v)]
    return [t.clone() if torch.is_tensor(t) else t for t in out] + [st.t, st.lead]


def _same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and torch.equal(x, y)):
                return False
        elif x != y:
            return False
    return True


@torch.no_grad()
def extras(sc, x, st, a_s, p):
    ad = sc.adapter; tail = ad.tail; A = ad.A
    Q, R0 = [], []
    for i in range(0, x.shape[0], CHUNK):
        xc = x[i:i + CHUNK]
        y, sl = st.flow(xc - st.offset)
        q = (y - ad.f(y)) / sl                                      # 带符号残差
        e0 = (ad.f(xc) - xc) ** 2                                   # NoTTA：恒等坐标
        Q.append(q if not tail else q[:, -tail:]); R0.append((e0 if not tail else e0[:, -tail:]).mean(1))
    q = torch.cat(Q).double(); R0 = torch.cat(R0).double()
    xr = (x if not tail else x[:, -tail:]).double()
    R, dl2, a = p.R.double(), p.dl2.double(), a_s.double()
    E = (1 - a) * dl2
    qb = q.mean(1); Rq = (q ** 2).mean(1); Rc = ((q - qb[:, None]) ** 2).mean(1)
    w = xr.mean(1); v = w - qb
    m, hw = st.m.double(), (A.z * st.sd).double()
    lo, hi = m - hw, m + hw
    rej = a < 0.5
    proj = torch.where(rej, torch.minimum(torch.maximum(v, lo), hi), v)
    corr = proj - v
    S = Rc + (w - proj) ** 2
    # ---- 核验 ----
    sc_ = lambda t: torch.maximum(t.abs(), torch.ones_like(t) * 1e-12)
    CHK['n_units'] += int(S.numel())
    if (~rej).any():
        CHK['P1'] = max(CHK['P1'], float(((S - R).abs() / sc_(R))[~rej].max()))
    inside = (v >= lo) & (v <= hi)
    if inside.any():
        CHK['P2'] = max(CHK['P2'], float(((S - R).abs() / sc_(R))[inside].max()))
    S3 = Rc + (w - torch.where(rej, torch.minimum(torch.maximum(w, lo), hi), w)) ** 2       # q̄ = 0 时（v = w）
    CHK['P3'] = max(CHK['P3'], float(((S3 - (Rc + E)).abs() / sc_(Rc + E)).max()))
    CHK['P4'] = max(CHK['P4'], float((torch.relu(E - S) / sc_(E)).max()))            # 相对：E 可达 1e8 量级，float32 的 dl² 舍入为绝对数十
    xs = (xr - q) + corr[:, None]                                  # 显式投影后的重构
    S5 = ((xr - xs) ** 2).mean(1)
    CHK['P5'] = max(CHK['P5'], float(((S5 - S).abs() / sc_(S)).max()))
    CHK['P6'] = max(CHK['P6'], float(((Rq - R).abs() / sc_(R)).max()))
    # ---- 逐窗口记录（通道聚合）----
    out_v = (v < lo) | (v > hi); out_w = (w < lo) | (w > hi); act = rej & out_v
    d = S - (R + E); tol = 1e-6 * ((R + E).abs() + 1e-10)
    f32 = lambda t: t.float().cpu()
    chs = dict(chC0=f32(R), chC1=f32(p.S), chC2=f32(S), chD0=f32(E), chD1=f32(R0 + E), chNoTTA=f32(R0)) if PH.get('field') else {}   # 现场集逐通道评测
    return dict(**chs, C0=f32(R.mean(1)), C1=f32(p.S.double().mean(1)), C2=f32(S.mean(1)), D0=f32(E.mean(1)), D1=f32((R0 + E).mean(1)), NoTTA=f32(R0.mean(1)),
                Rlev=f32((qb ** 2).mean(1)), Rcen=f32(Rc.mean(1)),
                n_rej=rej.sum(1).short().cpu(), n_outv=out_v.sum(1).short().cpu(), n_outw=out_w.sum(1).short().cpu(), n_act=act.sum(1).short().cpu(),
                n_act_win=(act & ~out_w).sum(1).short().cpu(), n_rej_outw=(rej & out_w).sum(1).short().cpu(),
                n_inc=(d > tol).sum(1).short().cpu(), n_dec=(d < -tol).sum(1).short().cpu(),
                corr_abs=f32((corr.abs() * act).sum(1)),
                corr_to_w=(act & ((corr * (w - v)) > 0)).sum(1).short().cpu(),            # 投影把重构水平移向观测水平（减小水平残差）
                lev_cut=f32(((w - v) ** 2 - (w - proj) ** 2).clamp_min(0).mean(1)),       # 投影减少的水平残差 q̄² − (w − Π v)²
                lev_add=f32(((w - proj) ** 2 - (w - v) ** 2).clamp_min(0).mean(1)))


_orig_score = SC.AnomalyScorer.score


def score_hook(self, x, st, a_s):
    p = _orig_score(self, x, st, a_s)                                  # 冻结计算，原样返回
    if PH['rec'] is not None:
        snap = _tensors(st)
        PH['rec'].append(extras(self, x, st, a_s, p))
        CHK['P7_batches'] += 1; CHK['P7_changed'] += int(not _same(snap, _tensors(st)))
    return p


_orig_cal = MD.ArchTTA.calibrate


def cal_hook(self, val, train):
    PH['rec'] = REC['val']
    vs = _orig_cal(self, val, train)
    PH['rec'] = REC['test']
    return vs


SC.AnomalyScorer.score = score_hook
MD.ArchTTA.calibrate = cal_hook


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); ds, ent, bb, seed = a.ds, a.entity, a.backbone, a.seed
    torch.set_num_threads(4); t0 = time.time()
    PH['field'] = ds in R20.PD.PERCH                                                   # 现场集 v3.3：另存逐通道分数（只增加输出，计算不变）
    scores, val, labels, m, rec = R20.run(ds, ent, bb, seed, torch.device('cuda'))
    cat = lambda L, k: torch.cat([d[k] for d in L]).numpy()
    out = {f'{pre}_{k}': cat(REC[pre], k) for pre in ('val', 'test') for k in REC[pre][0]}
    od = f'{RUNS_DIR}/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/{ent}.npz', **out, test_labels=np.asarray(labels).astype(np.int8), n_var=m.n_var)
    info = dict(ds=ds, entity=ent, backbone=bb, seed=seed, strict_timesnet=R20.strict_timesnet(), sec=round(time.time() - t0, 1), checks=CHK,
                C1_vs_run_maxabs=float(np.abs(out['test_C1'].astype(np.float64) - scores).max()),
                C1_vs_run_val_maxabs=float(np.abs(out['val_C1'].astype(np.float64) - val).max()))
    fz = f'{R20.OUT}/{ds}/{bb}/seed{seed}/{ent}/alpha1.0/B5_20/test_scores_w_tta.npy'      # 冻结 B5_20 正式结果（另一次 GPU 运行）
    if os.path.isfile(fz):
        r = np.load(fz).astype(np.float64); s = out['test_C1'].astype(np.float64)
        info['C1_vs_frozen_maxrel'] = float((np.abs(r - s) / np.maximum(np.abs(r), 1e-12)).max()) if len(r) == len(s) else None
        info['C1_vs_frozen_median_rel'] = float(np.median(np.abs(r - s) / np.maximum(np.abs(r), 1e-12))) if len(r) == len(s) else None
    nt = f'{T}/results/{"strict_tn/" if bb == "TIMESNET" else ""}NoTTA/{ds}/{bb}/seed{seed}/{ent}/test_scores.npy'   # TimesNet 用严格口径的 NoTTA
    if os.path.isfile(nt):
        r = np.load(nt).astype(np.float64); s = out['test_NoTTA'].astype(np.float64)
        info['notta_vs_results_maxrel'] = float((np.abs(r - s) / np.maximum(np.abs(r), 1e-12)).max()) if len(r) == len(s) else ('长度不同', len(r), len(s))
        info['notta_vs_results_median_rel'] = float(np.median(np.abs(r - s) / np.maximum(np.abs(r), 1e-12))) if len(r) == len(s) else None
    json.dump(info, open(f'{od}/{ent}.json', 'w'), indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
