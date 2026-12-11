"""B5_19_evid：Step 18 适应授权与异常证据解耦——在线分量导出（B5_14_arch 源码不改，适应轨迹不变）。

只在两处挂记录器，不改任何计算：
  MultiViewWitness.scoring_authorisation(obs, st, n)  记下本批振幅观测 obs（逐窗口局部对数振幅 amps、无完整历史的窗口数 n_excl、打分时有效区间 vlo/vhi）
  AnomalyScorer.score(x, st, a_s)                     记下逐窗口逐通道 R、dl²（水平超带距离的平方）、G2 评分授权 ã
验证流（calibrate 中阈值来源的那一遍）与测试流分别记录。导出后核对：R + (1 − ã)·dl² 的通道平均与 B5_14 的窗口分数一致。

用法（版本目录内；TimesNet 由 benchmark/code/strict_tn.py 包装成逐样本选周期的严格推理）：
  python export.py --ds SMD --entity machine-1-1 --backbone MLP --seed 0
输出 results/A1/B5_19_evid/<ds>/<骨干>/seed<k>/<实体>/export.npz 与 check.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

B14 = '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch'
sys.path.insert(0, B14)
import core.witness as CW                     # noqa: E402
import core.scorer as CS                      # noqa: E402
from core import data as PD                   # noqa: E402
from core.config import B                     # noqa: E402
import run as R14                             # noqa: E402  （B5_14 的 build，同一构造与种子）

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_19_evid'
REC = {'phase': None, 'obs': None, 'val': [], 'test': []}

_sa, _sc = CW.MultiViewWitness.scoring_authorisation, CS.AnomalyScorer.score


def _rec_sa(self, obs, st, n_windows):
    REC['obs'] = obs
    return _sa(self, obs, st, n_windows)


def _rec_score(self, x, st, a_s):
    p = _sc(self, x, st, a_s)
    if REC['phase'] in ('val', 'test'):
        o = REC['obs']; n = x.shape[0]
        amp = torch.full((n, p.R.shape[1]), float('nan'), device=p.R.device)
        amp[o.n_excl:] = o.amps
        REC[REC['phase']].append(dict(R=p.R.float().cpu(), dl2=p.dl2.float().cpu(), a=p.a_s.cpu().to(torch.uint8), amp=amp.float().cpu(),
                                      vlo=o.vlo.float().cpu(), vhi=o.vhi.float().cpu(), n=n))
    REC['obs'] = None
    return p


CW.MultiViewWitness.scoring_authorisation = _rec_sa
CS.AnomalyScorer.score = _rec_score


def pack(lst):
    out = {k: torch.cat([d[k] for d in lst]).numpy() for k in ('R', 'dl2', 'a', 'amp')}
    out['vlo'] = torch.stack([d['vlo'] for d in lst]).numpy(); out['vhi'] = torch.stack([d['vhi'] for d in lst]).numpy()
    out['bsz'] = np.array([d['n'] for d in lst], np.int64)                    # 每批窗口数（用于批内前缀统计与逐窗口区间）
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--entity', default=None)
    ap.add_argument('--backbone', default='MLP'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    ds, bb, seed = a.ds, a.backbone, a.seed; ent = a.entity or ds
    od = f'{OUT}/{ds}/{bb}/seed{seed}/{ent}'
    if os.path.isfile(f'{od}/check.json'):
        print('[skip]', od); return
    t0 = time.time()
    D, f, m = R14.build(ds, ent, bb, seed, torch.device(a.device))
    REC['phase'] = 'val'
    val = m.calibrate(D['val'], D['train'])
    REC['phase'] = 'test'
    S = []
    for i in range(0, len(D['test']), B):
        s, obs, parts, auth = m.step(D['test'][i:i + B].to(a.device))
        S.append(s.cpu())
    REC['phase'] = None
    S = torch.cat(S).numpy()
    V, Tt = pack(REC['val']), pack(REC['test'])
    rec_t = (Tt['R'].astype(np.float64) + (1 - Tt['a']) * Tt['dl2'].astype(np.float64)).mean(1)
    rec_v = (V['R'].astype(np.float64) + (1 - V['a']) * V['dl2'].astype(np.float64)).mean(1)
    strict = bool(getattr(sys.modules.get('models.timesnet.modeling_timesnet'), 'STRICT_PER_SAMPLE', False))
    ref = (f'/data/datasets/zpz/warehouse/TSA/results/strict_tn/A1/B5_14_arch' if strict else '/data/datasets/zpz/warehouse/TSA/results/A1/B5_14_arch') \
        + f'/{ds}/{bb}/seed{seed}/{ent}/alpha1.0/B5_14/test_scores_w_tta.npy'
    chk = dict(ds=ds, entity=ent, backbone=bb, seed=seed, strict_timesnet=strict, sec=round(time.time() - t0, 1),
               n_test=int(len(S)), n_val=int(len(val)), n_excl_test=int(np.isnan(Tt['amp'][:, 0]).sum()),
               recon_vs_run_test=float(np.abs(rec_t - S).max()), recon_vs_run_val=float(np.abs(rec_v - val).max()))
    if os.path.isfile(ref):
        r = np.load(ref).astype(np.float64)
        chk['run_vs_B5_14_maxabs'] = float(np.abs(r - S).max()) if len(r) == len(S) else None
        chk['run_vs_B5_14_maxrel'] = float((np.abs(r - S) / np.maximum(np.abs(r), 1e-12)).max()) if len(r) == len(S) else None
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/export.npz', **{f'val_{k}': v for k, v in V.items()}, **{f'test_{k}': v for k, v in Tt.items()},
                        test_S=S.astype(np.float32), val_S=np.asarray(val, np.float32))
    json.dump(chk, open(f'{od}/check.json', 'w'), indent=1)
    print(json.dumps(chk, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
