"""验收补充：在线授权与离线 K1b 不一致的单元是否全部是区间边界上的浮点平局。python 授权不一致诊断.py > 授权不一致诊断.txt
离线参照（timemem19.Auth）用 float64 重算源域逐点振幅求 [ℓ_lo, ℓ_hi]，却与 B5_19_evid 导出的 float32 测试振幅比较；
在线 B5_20 的源域与测试振幅出自同一函数、同一精度。若不一致单元到最近边界的距离都在 float32 舍入量级（~1e-7），即为离线参照的精度差，非实现差异。"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{T}/诊断/2612112244_MSL补充'); import msl_ext  # noqa
sys.path.insert(0, f'{T}/诊断/2612111654_时间记忆'); import timemem19 as TM  # noqa


def job(t):
    ds, ent, bb, s = t
    d = np.load(f'{TM.EV}/{ds}/{bb}/seed{s}/{ent}/export.npz'); au = TM.Auth(d, TM.source_amps(ds, ent, bb, None))
    A = np.load(f'{T}/results/A1/B5_20_k1b/check/{ds}/{bb}/seed{s}/{ent}/auth.npz'); out = dict(集=ds, 实体=ent, 骨干=bb, 种子=s)
    for pre, ctx in (('val', au.vt_tail), ('test', np.asarray(d['val_amp'], np.float64)[-(TM.NROLL - 1):] if au.contig else None)):
        K = au.stream(pre, ctx)[0]['K1b']; mm = np.argwhere(A[f'{pre}_a'] != K)
        amp = d[f'{pre}_amp'].astype(np.float64); bsz = d[f'{pre}_bsz']
        vlo = np.repeat(d[f'{pre}_vlo'], bsz, 0).astype(np.float64); vhi = np.repeat(d[f'{pre}_vhi'], bsz, 0).astype(np.float64)
        flo = au.L_lo - np.maximum(au.v_lo - vlo, 0); fhi = au.L_hi + np.maximum(vhi - au.v_hi, 0)
        i, c = mm[:, 0], mm[:, 1]
        dist = np.minimum(np.abs(amp[i, c] - flo[i, c]), np.abs(amp[i, c] - fhi[i, c])) if len(mm) else np.zeros(0)
        out.update({f'{pre}_不一致': len(mm), f'{pre}_到边界最大距离': float(dist.max()) if len(mm) else 0.0,
                    f'{pre}_在线判内': int(A[f'{pre}_a'][i, c].sum()) if len(mm) else 0})
    return out


if __name__ == '__main__':
    C = pd.read_csv(f'{HERE}/验收_逐运行一致性.csv'); C = C[(C['缺失'] == 0) & ((C['授权不一致_验证'] + C['授权不一致_测试']) > 0)]
    jobs = [tuple(x) for x in C[['集', '实体', '骨干', '种子']].itertuples(index=False)]
    with Pool(24) as p:
        R = pd.DataFrame(p.map(job, jobs))
    pass
    print('有不一致的运行', len(R), '；不一致单元 验证', int(R['val_不一致'].sum()), '测试', int(R['test_不一致'].sum()))
    print('与验收表核对一致：', int(R['val_不一致'].sum()) == int(C['授权不一致_验证'].sum()) and int(R['test_不一致'].sum()) == int(C['授权不一致_测试'].sum()))
    print('不一致单元到最近区间边界的最大距离：验证 %.3g，测试 %.3g' % (R['val_到边界最大距离'].max(), R['test_到边界最大距离'].max()))
    print('其中在线判"区间内"的比例：%.4f' % ((R['val_在线判内'].sum() + R['test_在线判内'].sum()) / max(1, R['val_不一致'].sum() + R['test_不一致'].sum())))
    print(R.groupby('集')[['val_不一致', 'test_不一致', 'val_到边界最大距离', 'test_到边界最大距离']].agg({'val_不一致': 'sum', 'test_不一致': 'sum', 'val_到边界最大距离': 'max', 'test_到边界最大距离': 'max'}).to_string())
