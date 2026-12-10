"""阶段 1：python train_pred.py <ds> <entity> <窗口长 10|100> → results/A1/B5_17_condwit/pred/<ds>_<entity>_L<L>.pt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import condwit as CW   # noqa: E402

if __name__ == '__main__':
    ds, ent, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    r = CW.fit_predictors(ds, ent, L, dev)
    os.makedirs(CW.PRED, exist_ok=True)
    p = f'{CW.PRED}/{ds}_{ent}_L{L}.pt'
    torch.save(r, p + '.tmp'); os.replace(p + '.tmp', p)
    print(ds, ent, L, 'n_train', r['n_train'], 'n_val', r['n_val'], 'loss', [round(x, 4) for x in r['losses']], 't_nn', round(r['t_nn'], 1), flush=True)
