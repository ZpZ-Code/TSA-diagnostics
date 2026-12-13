"""验收补充：在线 B5_20 与离线 K1b 的窗口分数差，是否落在"同一算法两次 GPU 运行"的漂移范围内。python 漂移对照.py > 漂移对照.txt
同一度量 max_i |a_i − b_i| / max(|b_i|, 1e-12)（窗口分数逐窗口相对差的最大值）、同一组运行：
  本轮  B5_20 在线测试窗口分数 vs 离线 K1b（B5_19_evid 导出 R、dl² + 离线授权）
  既往  B5_19_evid 导出运行的分数 vs B5_14 正式运行（两次运行同一 B5_14 轨道；check.json 的 run_vs_B5_14_maxrel）
另报"同授权"：离线分数改用在线授权 ã 重算，去掉边界浮点平局的影响，只剩 R 的 GPU 漂移。"""
import json, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); import verify_fz as V  # noqa


def job(t):
    ds, ent, bb, s, perch = t
    cd = f'{V.ON}/check/{ds}/{bb}/seed{s}/{ent}'
    if perch is not None or not os.path.isfile(f'{cd}/check.json'):
        return None
    ev = json.load(open(f'{V.EV}/{ds}/{bb}/seed{s}/{ent}/check.json'))
    d = np.load(f'{V.EV}/{ds}/{bb}/seed{s}/{ent}/export.npz'); au = V.TM.Auth(d, V.TM.source_amps(ds, ent, bb, None))
    At = au.stream('test', np.asarray(d['val_amp'], np.float64)[-(V.TM.NROLL - 1):] if au.contig else None)[0]['K1b']
    off = (d['test_R'].astype(np.float64) + (1 - At) * d['test_dl2'].astype(np.float64)).mean(1)
    on = np.load(f'{V.ON}/{ds}/{bb}/seed{s}/{ent}/alpha1.0/B5_20/test_scores_w_tta.npy').astype(np.float64)
    rel = np.abs(on - off) / np.maximum(np.abs(off), 1e-12)
    Ao = np.load(f'{cd}/auth.npz')['test_a'].astype(np.float64)                          # 用在线授权：去掉边界平局，只剩 R 的 GPU 漂移
    off2 = (d['test_R'].astype(np.float64) + (1 - Ao) * d['test_dl2'].astype(np.float64)).mean(1)
    rel2 = np.abs(on - off2) / np.maximum(np.abs(off2), 1e-12)
    return dict(集=ds, 实体=ent, 骨干=bb, 种子=s, 本轮_在线vs离线=float(rel.max()), 本轮_中位=float(np.median(rel)), 同授权_最大=float(rel2.max()), 同授权_中位=float(np.median(rel2)),
                既往_导出vsB5_14=ev.get('run_vs_B5_14_maxrel'), 本轮超过既往=(bool(rel.max() > ev['run_vs_B5_14_maxrel']) if ev.get('run_vs_B5_14_maxrel') is not None else np.nan))


if __name__ == '__main__':
    with Pool(32) as p:
        R = pd.DataFrame([r for r in p.map(job, V.tasks(), chunksize=2) if r])
    R['组'] = np.where(R['集'].isin(V.PUB), '主表', 'MSL/SMAP')
    pass
    pd.set_option('display.width', 200)
    print('每次运行先取逐窗口相对差的最大值；表中"中位"= 各运行最大值的中位数，"最大"= 各运行最大值的最大值。MSL/SMAP 导出没有 B5_14 正式运行作参照（既往列为空）。')
    g = R.groupby(['组', '骨干'])
    print(pd.DataFrame({'运行': g.size(), '本轮 中位': g['本轮_在线vs离线'].median(), '本轮 最大': g['本轮_在线vs离线'].max(),
                        '既往 中位': g['既往_导出vsB5_14'].median(), '既往 最大': g['既往_导出vsB5_14'].max(),
                        '本轮>既往 的运行比例': g['本轮超过既往'].mean(), '同授权 中位': g['同授权_最大'].median(), '同授权 最大': g['同授权_最大'].max()}).to_string(float_format=lambda x: f'{x:.3g}'))
