"""B5_17_condwit 单任务：python run_condwit.py <ds> <entity> <骨干> <C0|C1|C2|C3>（需先运行 train_pred.py）
输出 results/A1/B5_17_condwit/raw/<变体>/<任务>.pt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import condwit as CW   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_17_condwit/raw'

if __name__ == '__main__':
    ds, ent, bb, v = sys.argv[1:5]
    res = CW.run_task(ds, ent, bb, v)
    o = f'{OUT}/{v}'; os.makedirs(o, exist_ok=True)
    torch.save(res, f'{o}/{ds}_{ent}_{bb}.pt.tmp'); os.replace(f'{o}/{ds}_{ent}_{bb}.pt.tmp', f'{o}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, v, 'follow', round(float(res['follow'].float().mean()), 4), 'p_b', round(float(res['p_b'].float().mean()), 4),
          'revoked', round(float(res['revoked'].mean()), 5), 't_test', round(res['t_test']), 't_cond', round(res['t_cond'], 2), flush=True)
