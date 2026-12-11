"""B5_15_xauth 单任务：python run_xauth.py <ds> <entity> <骨干> <F1A1|F1A2|F1A3|F2A1|F2A2|F2A3|R>
输出 results/A1/B5_15_xauth/raw/<变体>/<任务>.pt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xauth as X   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_15_xauth/raw'

if __name__ == '__main__':
    ds, ent, bb, v = sys.argv[1:5]
    res = X.run_task(ds, ent, bb, v)
    o = f'{OUT}/{v}'; os.makedirs(o, exist_ok=True)
    torch.save(res, f'{o}/{ds}_{ent}_{bb}.pt.tmp'); os.replace(f'{o}/{ds}_{ent}_{bb}.pt.tmp', f'{o}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, v, 'follow', round(float(res['follow'].mean()), 4), 'admit', round(float(res['admit'].mean()), 4),
          'p_follow', round(float(res['p_follow'].mean()), 4), 'p_admit', round(float(res['p_admit'].mean()), 4), 't', round(res['t_test']), flush=True)
