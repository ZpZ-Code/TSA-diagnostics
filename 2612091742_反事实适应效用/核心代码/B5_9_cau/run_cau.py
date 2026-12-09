"""B5_9_cau 单任务运行：python run_cau.py <ds> <entity> <骨干> <策略 U0|U1|U2|CU|CH>
输出 results/A1/B5_9_cau/raw/<策略>/<ds>_<entity>_<骨干>.pt：测试 / 验证窗口分数（G2 评分）、窗口标签、
逐批决策（u、a、ŷ、批水平、决策前 m、sd）、逐窗口 r 与 E 的通道均值、源域效用报告与原始样本（U1 / U2）、计时与参数量。"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cau as C   # noqa: E402

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_9_cau/raw'

if __name__ == '__main__':
    ds, ent, bb, pol = sys.argv[1:5]
    s, val, labels, m = C.run_task(ds, ent, bb, pol)
    comp = {}
    for ph in ('val', 'test'):
        r, E = [], []
        for b in m.rec[ph]:
            a_s = C.DC.g2_authorisation(b['amps'], b['n_excl'], b['vlo'], b['vhi'], b['prev'], b['r'].shape[0])
            r.append(b['r'].mean(1)); E.append(((1 - a_s) * b['dl2']).mean(1))
        comp[ph] = dict(r=torch.cat(r).numpy(), E=torch.cat(E).numpy())
    o = f'{OUT}/{pol}'; os.makedirs(o, exist_ok=True)
    torch.save(dict(test=s, val=val, labels=labels, dec=m.dec, comp=comp, src=m.src, src_raw=getattr(m, 'src_raw', None),
                    timing=m.timing, n_params=getattr(m, 'n_params', 0), n_var=m.n_var, tail=m.tail,
                    traj_m=torch.stack([t['m'] for t in m.rec['traj']]), sd0=m.sd0_.cpu(), lo_b=m.lo_b.cpu(), hi_b=m.hi_b.cpu()),
               f'{o}/{ds}_{ent}_{bb}.pt.tmp')
    os.replace(f'{o}/{ds}_{ent}_{bb}.pt.tmp', f'{o}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, pol, 'batches', m.t, 'timing', {k: round(v, 2) for k, v in m.timing.items()},
          'src', {k: v for k, v in m.src.items() if k in ('learn', 'holdout')}, flush=True)
