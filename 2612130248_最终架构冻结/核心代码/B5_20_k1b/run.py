"""B5_20_k1b（最终架构）：运行一个任务 =（数据集实体, 骨干, 种子），按基准协议：测试流按顺序每批 256 个窗口，每批先打分、再适应；
骨干冻结；阈值取验证分数的 (100 − α) 分位。TimesNet 必须由 benchmark/code/strict_tn.py 包装（逐样本选周期的严格因果推理）。

  python run.py --ds SMD --entity machine-1-1 --backbone MLP --seed 0 [--check]
  python ../../../benchmark/code/strict_tn.py ../../_shared/third_party/CANDI_backbone run.py --ds ... --backbone TIMESNET ...
  （MSL / SMAP 的实体为通道名，如 --ds MSL --entity P-15；现场集 v3.3 设 V1_PERCH=.../perch33_s<种子>）
输出：results/A1/B5_20_k1b/<ds>/<骨干>/seed<k>/<实体>/alpha<α>/B5_20/{test_scores_w_tta.npy, result.json}（现场集另存逐通道分数）。
--check（实现验收）：另存 check/<ds>/<骨干>/seed<k>/<实体>/{auth.npz, check.json}：
  auth.npz    验证流 / 测试流逐窗口逐通道评分授权 ã（uint8）与验证窗口分数
  check.json  与 B5_19_evid 导出（B5_14 轨道）逐窗口比较 R、dl² 与逐批动态振幅区间：适应轨迹不变时二者只差 GPU 浮点误差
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
OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_20_k1b'
EXPORT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_19_evid'
TAG = 'B5_20'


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


def strict_timesnet():
    return bool(getattr(sys.modules.get('models.timesnet.modeling_timesnet'), 'STRICT_PER_SAMPLE', False))


def build(ds, entity, bb, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    D = PD.load_entity(ds, entity, INPUT_WIN[bb])
    f = build_backbone(bb, ds, entity, seed, PD.NVAR[ds], PD.WIN, device)
    if bb == 'TIMESNET' and not strict_timesnet():
        raise RuntimeError('TimesNet 必须经 benchmark/code/strict_tn.py 包装运行（严格因果口径）')
    return D, f, ArchTTA(f, PD.NVAR[ds], device, test_contiguous=PD.test_continues_train(ds, entity))


def run(ds, entity, bb, seed, device, record=False):
    """→ (测试分数, 验证分数, 测试窗口标签, 方法对象, 逐批记录)"""
    D, f, m = build(ds, entity, bb, seed, device)
    m.record = record
    val = m.calibrate(D['val'], D['train'])
    scores, scores_ch, rec = [], [], dict(follow=[], admit=[], learn=[], parts=[])
    for i in range(0, len(D['test']), B):
        x = D['test'][i:i + B].to(device)
        s, obs, parts, auth = m.step(x)                      # 先打分、再适应
        scores.append(s.cpu()); scores_ch.append(parts.S.cpu())
        rec['follow'].append(auth.follow.cpu()); rec['admit'].append(auth.admit.cpu()); rec['learn'].append(auth.learn[:, 0].cpu())
        if record:
            rec['parts'].append(dict(R=parts.R.cpu(), dl2=parts.dl2.cpu(), a=parts.a_s.cpu(), vlo=obs.vlo.cpu(), vhi=obs.vhi.cpu()))
    m.test_ch = torch.cat(scores_ch).numpy()
    return torch.cat(scores).numpy(), val, D['test_labels'], m, rec


def check(ds, entity, bb, seed, val, m, rec, root):
    """实现验收：保存逐窗口评分授权；与 B5_19_evid 导出比较适应轨迹（R、dl²、逐批动态区间）"""
    cat = lambda L, k: torch.cat([d[k] for d in L]).numpy()
    stk = lambda L, k: torch.stack([d[k] for d in L]).numpy()
    V, T_ = m.val_rec, rec['parts']
    od = f'{root}/check/{ds}/{bb}/seed{seed}/{entity}'; os.makedirs(od, exist_ok=True)
    np.savez_compressed(f'{od}/auth.npz', val_a=cat(V, 'a').astype(np.uint8), test_a=cat(T_, 'a').astype(np.uint8), val_S=np.asarray(val, np.float32))
    out = dict(ds=ds, entity=entity, backbone=bb, seed=seed, strict_timesnet=strict_timesnet())
    ex = f'{EXPORT}/{ds}/{bb}/seed{seed}/{entity}/export.npz'
    if os.path.isfile(ex):
        e = np.load(ex)
        for pre, L in (('val', V), ('test', T_)):
            for k in ('R', 'dl2'):
                a, b = cat(L, k).astype(np.float64), e[f'{pre}_{k}'].astype(np.float64)
                out[f'{pre}_{k}_maxabs'] = float(np.abs(a - b).max()) if a.shape == b.shape else None
                out[f'{pre}_{k}_maxrel'] = float((np.abs(a - b) / np.maximum(np.abs(b), 1e-6)).max()) if a.shape == b.shape else None
            for k in ('vlo', 'vhi'):
                a, b = stk(L, k).astype(np.float64), e[f'{pre}_{k}'].astype(np.float64)
                out[f'{pre}_{k}_maxabs'] = float(np.abs(a - b).max()) if a.shape == b.shape else None
            out[f'{pre}_shape_ok'] = bool(cat(L, 'R').shape == e[f'{pre}_R'].shape)
    else:
        out['export_missing'] = ex
    json.dump(out, open(f'{od}/check.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--entity', default=None)
    ap.add_argument('--backbone', default='MLP', choices=sorted(INPUT_WIN)); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out_root', default=OUT); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--force', action='store_true'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds, bb, seed = a.ds, a.backbone, a.seed
    entity = a.entity or ds
    outs = {al: f'{a.out_root}/{ds}/{bb}/seed{seed}/{entity}/alpha{al}/{TAG}' for al in ALPHAS}
    if not a.force and all(os.path.isfile(f'{o}/result.json') for o in outs.values()):
        print('[skip] done', ds, entity, bb, seed); return
    t0 = time.time()
    scores, val, labels, m, rec = run(ds, entity, bb, seed, torch.device(a.device), record=a.check)
    sec = time.time() - t0
    for al, o in outs.items():
        thr = float(np.percentile(val, 100 - al))
        os.makedirs(o, exist_ok=True)
        np.save(f'{o}/test_scores_w_tta.npy', scores.astype(np.float32))
        if ds in PD.PERCH:
            np.save(f'{o}/test_scores_ch_w_tta.npy', m.test_ch.astype(np.float32)); np.save(f'{o}/val_scores_ch.npy', m.val_ch.astype(np.float32))
        res = dict(method='B5_20_k1b', alpha=al, threshold=thr, window=window_metrics(scores, labels, thr), strict_timesnet=strict_timesnet(),
                   seconds=sec, n_batches=m.state.t, **m.summary())
        json.dump(res, open(f'{o}/result.json.tmp', 'w'), indent=1)
        os.replace(f'{o}/result.json.tmp', f'{o}/result.json')
    if a.check:
        check(ds, entity, bb, seed, val, m, rec, a.out_root)
    w = res['window']
    print(f'[{ds} {entity} {bb} s{seed}] {sec:.0f}s AUPRC/AUROC {w.get("AUPRC", float("nan")):.4f}/{w.get("AUROC", float("nan")):.4f}', flush=True)


if __name__ == '__main__':
    main()
