"""B5_22_orgate（Step 27 对照，未冻结）：分量级交叉授权 vs 共享正常性门 g = a ∨ κ。
冻结的 B5_20_k1b 源码不改：只读导入，只在测试流把 authorise 返回的 follow、admit 都换成 g（OR 分支）。
验证流本来不调用 authorise（标定里跟随器直接用振幅判决），所以验证流程不变；prev_auth 仍由 update 写入原始 a（obs.a）。
评分、保序流、K1b、原始振幅判决、尺度更新、源域标定全部不变。

  python run_or.py <ds> <实体> <骨干> --mode ORIG|OR [--seed 0]   （TimesNet 经 strict_tn.py 包装）
ORIG：冻结原方法 + 只读记录（性能直接复用已有结果；本运行只为在同一记录口径下比较轨迹，并核对与冻结结果一致）。
每个测试批，在 update 之前、同一更新前状态下核验（两个分支都做）：
  ① 有效振幅区间单步等价：分别按 admit = κ 与 admit = g 模拟扩展，比较有效区间 [min(v_lo, V_lo), max(v_hi, V_hi)]（应逐位相同），
     并统计内部存储 V_lo / V_hi 是否不同；
  ② a = 0、κ = 1 的通道：|λ − m| ≤ z·sd（共享门让水平中心跟随时的移动上界）。
记录：逐批 a、κ、触发掩码、更新后的 m、sd、offset、有效区间、保序流参数范数；逐窗口 S、R、E（通道平均）。
输出 results/A1/B5_22_orgate/<分支>/<ds>/<骨干>/seed<s>/<实体>.npz / .json"""
import argparse, json, os, sys, time

import numpy as np
import torch

T = '/data/datasets/zpz/warehouse/TSA'; V = f'{T}/baselines/A1/B5_20_k1b'
sys.path.insert(0, V)
import run as R20                                      # noqa: E402
from core import model as MD, scorer as SC             # noqa: E402
from core.ops import batch_level                        # noqa: E402

OUT = f'{T}/results/A1/B5_22_orgate'
MODE = {'m': 'ORIG', 'test': False}
REC = {k: [] for k in ('a', 'kap', 'trig', 'm', 'sd', 'offset', 'vlo', 'vhi', 'flow', 'S', 'R', 'E')}
CHK = dict(n_batches=0, eff_interval_maxdiff=0.0, internal_store_diff_channels=0, trig_channels=0, center_bound_violations=0,
           center_move_over_halfwidth_max=0.0)

_orig_score = SC.AnomalyScorer.score


def score_hook(self, x, st, a_s):
    p = _orig_score(self, x, st, a_s)
    if MODE['test']:
        REC['S'].append(p.S.mean(1).cpu()); REC['R'].append(p.R.mean(1).cpu()); REC['E'].append(((1 - a_s) * p.dl2).mean(1).cpu())
    return p


_orig_cal = MD.ArchTTA.calibrate


def cal_hook(self, val, train):
    vs = _orig_cal(self, val, train); MODE['test'] = True
    return vs


_orig_auth = MD.ArchTTA.authorise


def auth_hook(self, x, obs):
    au = _orig_auth(self, x, obs)
    if MODE['test'] and MODE['m'] == 'OR':
        g = (au.follow > 0) | au.admit.bool()
        au.follow = g.to(au.follow.dtype); au.admit = g.to(au.admit.dtype)
    return au


def sim_expand(lo, hi, vm, mask, A):
    """复刻 AmplitudeWitness.expand 的单步，返回 (内部 V_lo, V_hi, 有效区间)"""
    if not mask.any():
        nlo, nhi = lo, hi
    elif lo is None:
        nlo, nhi = torch.where(mask, vm, A.v_lo), torch.where(mask, vm, A.v_hi)
    else:
        nlo, nhi = torch.where(mask, torch.minimum(lo, vm), lo), torch.where(mask, torch.maximum(hi, vm), hi)
    elo, ehi = (A.v_lo, A.v_hi) if nlo is None else (torch.minimum(A.v_lo, nlo), torch.maximum(A.v_hi, nhi))
    return nlo, nhi, elo, ehi


_orig_update = MD.ArchTTA.update


def update_hook(self, x, obs, auth):
    st = self.state; A = self.anchor
    if MODE['test']:
        a = obs.a > 0; kap = self.W.level.admit_mask(x, st)                       # 原始 a、κ（更新前状态）
        g = a | kap; trig = (~a) & kap
        # ① 有效区间单步等价（同一更新前状态）
        lo0, hi0 = st.vadm_lo, st.vadm_hi
        r1 = sim_expand(lo0, hi0, obs.vm, kap, A); r2 = sim_expand(lo0, hi0, obs.vm, g, A)
        CHK['eff_interval_maxdiff'] = max(CHK['eff_interval_maxdiff'], float((r1[2] - r2[2]).abs().max()), float((r1[3] - r2[3]).abs().max()))
        if r1[0] is not None and r2[0] is not None:
            CHK['internal_store_diff_channels'] += int(((r1[0] != r2[0]) | (r1[1] != r2[1])).sum())
        elif (r1[0] is None) != (r2[0] is None):
            CHK['internal_store_diff_channels'] += int(g.sum())
        # ② 水平中心移动上界
        lam = batch_level(x); hw = A.z * st.sd
        if trig.any():
            mv = (lam - st.m).abs()[trig] / hw[trig]
            CHK['center_move_over_halfwidth_max'] = max(CHK['center_move_over_halfwidth_max'], float(mv.max()))
            CHK['center_bound_violations'] += int((mv > 1 + 1e-6).sum())
        CHK['trig_channels'] += int(trig.sum()); CHK['n_batches'] += 1
        REC['a'].append(a.cpu()); REC['kap'].append(kap.cpu()); REC['trig'].append(trig.cpu())
    _orig_update(self, x, obs, auth)
    if MODE['test']:
        vlo, vhi = self.W.amplitude.interval(st)
        REC['m'].append(st.m.float().cpu()); REC['sd'].append(torch.as_tensor(st.sd).float().cpu()); REC['offset'].append(st.offset.float().cpu())
        REC['vlo'].append(vlo.float().cpu()); REC['vhi'].append(vhi.float().cpu())
        REC['flow'].append(float(torch.cat([p.detach().reshape(-1) for p in st.flow.parameters()]).norm()))


SC.AnomalyScorer.score = score_hook
MD.ArchTTA.calibrate = cal_hook
MD.ArchTTA.authorise = auth_hook
MD.ArchTTA.update = update_hook


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
    ap.add_argument('--mode', required=True, choices=['ORIG', 'OR']); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); MODE['m'] = a.mode; ds, ent, bb, seed = a.ds, a.entity, a.backbone, a.seed
    torch.set_num_threads(4); t0 = time.time()
    scores, val, labels, m, rec = R20.run(ds, ent, bb, seed, torch.device('cuda'))
    od = f'{OUT}/{a.mode}/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    cat = lambda k: torch.cat(REC[k]).numpy(); stk = lambda k: torch.stack(REC[k]).numpy()
    np.savez_compressed(f'{od}/{ent}.npz', test_S=cat('S'), test_R=cat('R'), test_E=cat('E'), val_S=np.asarray(val, np.float32),
                        test_labels=np.asarray(labels).astype(np.int8), flow=np.array(REC['flow']),
                        **{k: stk(k) for k in ('a', 'kap', 'trig', 'm', 'sd', 'offset', 'vlo', 'vhi')})
    info = dict(ds=ds, entity=ent, backbone=bb, seed=seed, mode=a.mode, strict_timesnet=R20.strict_timesnet(), sec=round(time.time() - t0, 1),
                checks=CHK, S_vs_run_maxabs=float(np.abs(cat('S').astype(np.float64) - scores).max()))
    fz = f'{R20.OUT}/{ds}/{bb}/seed{seed}/{ent}/alpha1.0/B5_20/test_scores_w_tta.npy'
    if os.path.isfile(fz):
        r = np.load(fz).astype(np.float64); s = cat('S').astype(np.float64)
        info['S_vs_frozen_maxrel'] = float((np.abs(r - s) / np.maximum(np.abs(r), 1e-12)).max())
        info['S_vs_frozen_median_rel'] = float(np.median(np.abs(r - s) / np.maximum(np.abs(r), 1e-12)))
    json.dump(info, open(f'{od}/{ent}.json', 'w'), indent=1); print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
