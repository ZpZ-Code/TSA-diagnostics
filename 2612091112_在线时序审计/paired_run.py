"""在线时序审计：原版与修正版的配对运行（固定诊断任务，种子 0）。

  python paired_run.py VERSION DS ENTITY BB
与版本自带 run.py 的 run() 完全相同的流程（标定 → 测试流按批先打分再适应），额外记录每批逐通道的振幅见证判决 a。
输出到 results/audit_2612091112/<VERSION>/<ds>/<bb>/seed0/<entity>/alpha<α>/<VERSION>/：
  test_scores_w_tta.npy、result.json（标准布局，可交 v1_point_metrics 计数），以及 alpha0.5 下的 audit.npz（a、验证分数）。"""
import importlib, json, os, sys
import numpy as np
import torch

ROOT = '/data/datasets/zpz/warehouse/TSA/baselines/A1'
OUT = '/data/datasets/zpz/warehouse/TSA/results/audit_2612091112'
ver, ds, ent, bb = sys.argv[1:5]
sys.path.insert(0, f'{ROOT}/{ver}')
R = importlib.import_module('run')
from bcore.method import B57, B   # noqa: E402

torch.manual_seed(0); np.random.seed(0)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
f = R.build_backbone(bb, ds, ent, 0, R.PD.NVAR[ds], R.PD.WIN, dev)
m = B57(f, R.PD.NVAR[ds], dev, 0, key=f'{ds}_{ent}')
val = m.calibrate(D['val'], D['train'], log=lambda *_: None)
scores, A = [], []
for i in range(0, len(D['test']), B):
    x = D['test'][i:i + B].to(dev)
    scores.append(m.score(x).cpu()); A.append(m._w['a'].cpu())
    m.adapt(x)
scores = torch.cat(scores).numpy(); A = torch.stack(A).numpy(); labels = D['test_labels']
for al in R.ALPHAS:
    o = f'{OUT}/{ver}/{ds}/{bb}/seed0/{ent}/alpha{al}/{ver}'; os.makedirs(o, exist_ok=True)
    thr = float(np.percentile(val, 100 - al))
    np.save(f'{o}/test_scores_w_tta.npy', scores.astype(np.float32))
    json.dump(dict(method=ver, alpha=al, threshold=thr, window=R.window_metrics(scores, labels, thr)), open(f'{o}/result.json', 'w'), indent=1)
    if al == R.ALPHAS[0]:
        np.savez_compressed(f'{o}/audit.npz', a=A, val=val.astype(np.float32), labels=labels)
print(ver, ds, ent, bb, 'a_mean', float(A.mean()), flush=True)
