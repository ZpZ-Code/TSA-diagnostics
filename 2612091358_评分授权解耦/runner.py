"""一次真实在线运行（B5_8_leanfix 流程，评分授权取 G<mode>），保存导出分量、状态轨迹与分数。

  python runner.py MODE DS ENTITY BB
-> results/decouple_2612091358/raw/<DS>_<ENTITY>_<BB>_G<MODE>.pt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decouple as DC   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/decouple_2612091358/raw'
mode, ds, ent, bb = int(sys.argv[1]), *sys.argv[2:5]
s, val, labels, m = DC.run_task(ds, ent, bb, 0, mode)
os.makedirs(OUT, exist_ok=True)
torch.save(dict(test=s, val=val, labels=labels, rec=m.rec, t=m.t), f'{OUT}/{ds}_{ent}_{bb}_G{mode}.pt.tmp')
os.replace(f'{OUT}/{ds}_{ent}_{bb}_G{mode}.pt.tmp', f'{OUT}/{ds}_{ent}_{bb}_G{mode}.pt')
print(ds, ent, bb, 'G', mode, 'batches', m.t, flush=True)
