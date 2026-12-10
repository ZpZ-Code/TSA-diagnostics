"""B5_16_nca 单任务：python run_nca.py <ds> <entity> <骨干> <N0|N1|N2>
输出 results/A1/B5_16_nca/raw/<变体>/<任务>.pt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nca as N   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_16_nca/raw'

if __name__ == '__main__':
    ds, ent, bb, v = sys.argv[1:5]
    res = N.run_task(ds, ent, bb, v)
    o = f'{OUT}/{v}'; os.makedirs(o, exist_ok=True)
    torch.save(res, f'{o}/{ds}_{ent}_{bb}.pt.tmp'); os.replace(f'{o}/{ds}_{ent}_{bb}.pt.tmp', f'{o}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, v, 'h', round(float(res['h'].float().mean()), 4), 'follow', round(float(res['follow'].float().mean()), 4),
          'admit', round(float(res['admit'].float().mean()), 4), 't', round(res['t_test']), flush=True)
