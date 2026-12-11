"""B5_18_ablate 单任务（标准结果目录，供 ax_main3.py / field_a1.py 计数）：
  python run_ablate.py --variant <F1A3|F2A2|F2A3|W1|P1|P2> --ds SMD --entity machine-1-1 --backbone MLP --seed 0
输出 results/A1/B5_18_ablate/<ds>/<骨干>/seed<k>/<实体>/alpha<α>/<变体>/{test_scores_w_tta.npy, result.json}（现场集另存逐通道分数）"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablate as AB                                   # noqa: E402
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch')
from core import data as PD                           # noqa: E402
from core.backbones import build_backbone, INPUT_WIN  # noqa: E402
from core.config import B                             # noqa: E402
import run as R14                                     # noqa: E402  （B5_14 的 window_metrics 与 ALPHAS）

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_18_ablate'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=AB.VARIANTS)
    ap.add_argument('--ds', required=True); ap.add_argument('--entity', default=None)
    ap.add_argument('--backbone', required=True, choices=sorted(INPUT_WIN)); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_root', default=OUT); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds, bb, seed, v = a.ds, a.backbone, a.seed, a.variant
    ent = a.entity or ds
    outs = {al: f'{a.out_root}/{ds}/{bb}/seed{seed}/{ent}/alpha{al}/{v}' for al in R14.ALPHAS}
    if all(os.path.isfile(f'{o}/result.json') for o in outs.values()):
        print('[skip] done'); sys.exit(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed); np.random.seed(seed)
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, dev)
    m = AB.build(v, f, PD.NVAR[ds], dev, PD.test_continues_train(ds, ent))
    t0 = time.time()
    val = m.calibrate(D['val'], D['train'])
    sc, sch = [], []
    for i in range(0, len(D['test']), B):
        s, obs, parts, auth = m.step(D['test'][i:i + B].to(dev))
        sc.append(s.cpu()); sch.append(parts.S.cpu())
        if hasattr(m, 'rec'):
            m.rec.clear()
    scores, test_ch = torch.cat(sc).numpy(), torch.cat(sch).numpy()
    sec = time.time() - t0
    for al, o in outs.items():
        thr = float(np.percentile(val, 100 - al))
        os.makedirs(o, exist_ok=True)
        np.save(f'{o}/test_scores_w_tta.npy', scores.astype(np.float32))
        if ds in PD.PERCH:
            np.save(f'{o}/test_scores_ch_w_tta.npy', test_ch.astype(np.float32)); np.save(f'{o}/val_scores_ch.npy', m.val_ch.astype(np.float32))
        res = dict(method=f'B5_18_ablate/{v}', alpha=al, threshold=thr, window=R14.window_metrics(scores, D['test_labels'], thr), seconds=sec)
        json.dump(res, open(f'{o}/result.json.tmp', 'w'), indent=1); os.replace(f'{o}/result.json.tmp', f'{o}/result.json')
    print(ds, ent, bb, seed, v, f'{sec:.0f}s', res['window'].get('AUPRC'), flush=True)
