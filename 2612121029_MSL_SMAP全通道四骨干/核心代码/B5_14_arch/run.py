"""运行一个任务 =（数据集实体, 骨干, 种子），按基准协议：测试流按顺序每批 256 个窗口，每批先打分、再适应；骨干冻结；
阈值取验证分数的 (100 − α) 分位。

  python run.py --ds SMD --entity machine-1-1 --backbone MLP --seed 0 [--out_root DIR] [--raw]
输出：<out_root>/<ds>/<骨干>/seed<k>/<实体>/alpha<α>/B5_14/{test_scores_w_tta.npy, result.json}（现场集另存逐通道分数）；
--raw 另存 <out_root>/raw/<ds>_<实体>_<骨干>.pt（测试 / 验证窗口分数、窗口标签、逐批授权）。
"""
import argparse, json, os, sys, time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import data as PD                          # noqa: E402
from core.backbones import build_backbone, INPUT_WIN  # noqa: E402
from core.config import B                            # noqa: E402
from core.model import ArchTTA                       # noqa: E402

ALPHAS = (0.5, 1.0, 5.0)
OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_14_arch'
TAG = 'B5_14'


def window_metrics(scores, labels, thr):
    if not np.isfinite(scores).all():
        return dict(diverged=True)
    out = {'AUROC': float(roc_auc_score(labels, scores))}
    p, r, _ = precision_recall_curve(labels, scores)
    out['AUPRC'] = float(auc(r, p))
    out['BestF1'] = float(np.max(2 * p * r / (p + r + 1e-12)))
    pred = scores > thr
    tp = np.sum(pred & (labels == 1)); fp = np.sum(pred & (labels == 0)); fn = np.sum(~pred & (labels == 1))
    P = tp / (tp + fp + 1e-12); R = tp / (tp + fn + 1e-12)
    out.update(Precision=float(P), Recall=float(R), F1=float(2 * P * R / (P + R + 1e-12)))
    return out


def build(ds, entity, bb, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    D = PD.load_entity(ds, entity, INPUT_WIN[bb])
    f = build_backbone(bb, ds, entity, seed, PD.NVAR[ds], PD.WIN, device)
    return D, f, ArchTTA(f, PD.NVAR[ds], device, test_contiguous=PD.test_continues_train(ds, entity))


def run(ds, entity, bb, seed, device):
    """→ (测试分数, 验证分数, 测试窗口标签, 方法对象, 逐批记录)"""
    D, f, m = build(ds, entity, bb, seed, device)
    val = m.calibrate(D['val'], D['train'])
    scores, scores_ch, rec = [], [], dict(follow=[], admit=[], learn=[])
    for i in range(0, len(D['test']), B):
        x = D['test'][i:i + B].to(device)
        s, obs, parts, auth = m.step(x)                      # 先打分、再适应
        scores.append(s.cpu()); scores_ch.append(parts.S.cpu())
        rec['follow'].append(auth.follow.cpu()); rec['admit'].append(auth.admit.cpu()); rec['learn'].append(auth.learn[:, 0].cpu())
    m.test_ch = torch.cat(scores_ch).numpy()
    return torch.cat(scores).numpy(), val, D['test_labels'], m, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--entity', default=None)
    ap.add_argument('--backbone', default='MLP', choices=sorted(INPUT_WIN)); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out_root', default=OUT); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--force', action='store_true'); ap.add_argument('--raw', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds, bb, seed = a.ds, a.backbone, a.seed
    entity = a.entity or ds
    outs = {al: f'{a.out_root}/{ds}/{bb}/seed{seed}/{entity}/alpha{al}/{TAG}' for al in ALPHAS}
    if not a.force and all(os.path.isfile(f'{o}/result.json') for o in outs.values()):
        print('[skip] done', ds, entity, bb, seed); return
    t0 = time.time()
    scores, val, labels, m, rec = run(ds, entity, bb, seed, torch.device(a.device))
    sec = time.time() - t0
    for al, o in outs.items():
        thr = float(np.percentile(val, 100 - al))
        os.makedirs(o, exist_ok=True)
        np.save(f'{o}/test_scores_w_tta.npy', scores.astype(np.float32))
        if ds in PD.PERCH:
            np.save(f'{o}/test_scores_ch_w_tta.npy', m.test_ch.astype(np.float32)); np.save(f'{o}/val_scores_ch.npy', m.val_ch.astype(np.float32))
        res = dict(method='B5_14_arch', alpha=al, threshold=thr, window=window_metrics(scores, labels, thr),
                   seconds=sec, n_batches=m.state.t, **m.summary())
        json.dump(res, open(f'{o}/result.json.tmp', 'w'), indent=1)
        os.replace(f'{o}/result.json.tmp', f'{o}/result.json')
    if a.raw:
        os.makedirs(f'{a.out_root}/raw', exist_ok=True)
        p = f'{a.out_root}/raw/{ds}_{entity}_{bb}.pt'
        torch.save(dict(test=scores, val=val, labels=labels, **{k: torch.stack(v) if k != 'learn' else torch.cat(v) for k, v in rec.items()}), p + '.tmp')
        os.replace(p + '.tmp', p)
    w = res['window']
    print(f'[{ds} {entity} {bb} s{seed}] {sec:.0f}s AUPRC/AUROC {w["AUPRC"]:.4f}/{w["AUROC"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
