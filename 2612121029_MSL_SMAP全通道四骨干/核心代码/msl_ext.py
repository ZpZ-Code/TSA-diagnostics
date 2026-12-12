"""MSL / SMAP 数据入口（不改 B5_14 / B5_19 源码）：给 B5_14 的 core.data 补上 MSL、SMAP，再原样运行目标脚本。
python msl_ext.py <脚本.py> [脚本参数 ...]（可被 strict_tn.py 包装：strict_tn.py <模型包> msl_ext.py export.py ...）
MSL、SMAP 读取与基准管线 benchmark/code/run_entity.py 完全相同：实体名为子序列（如 P-15）时只读该子序列；实体名 = 数据集名时按通道名排序首尾拼接（OmniAnomaly 约定）。
test_continues_train(MSL/SMAP) = False：拼接后的测试段与训练段末尾不是同一条记录的连续延续，无法证明连续（与该函数对无法证明的情况的规定一致）。"""
import os, runpy, sys
import numpy as np

B14 = '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_14_arch'
sys.path.insert(0, B14)
from core import data as PD            # noqa: E402

_load_raw, _contig = PD.load_raw, PD.test_continues_train
EXT = {'MSL': 55, 'SMAP': 25}


def load_raw(ds, entity):
    if ds not in EXT:
        return _load_raw(ds, entity)
    if entity != ds:                                   # 2026-12-11：单个子序列作实体（M2N2 的做法，MSL P-15、SMAP T-3）
        tr, _ = PD._part(ds, f'{entity}_train'); te, y = PD._part(ds, f'{entity}_test')
        return tr.astype(np.float32), te.astype(np.float32), y
    chans = sorted(p[:-6] for p in os.listdir(f'{PD.DATA}/{ds}') if p.endswith('_train'))
    trs, tes, ys = [], [], []
    for c in chans:
        a, _ = PD._part(ds, f'{c}_train'); b, yy = PD._part(ds, f'{c}_test')
        trs.append(a); tes.append(b); ys.append(yy)
    return np.concatenate(trs).astype(np.float32), np.concatenate(tes).astype(np.float32), np.concatenate(ys)


PD.load_raw = load_raw
PD.test_continues_train = lambda ds, entity: False if ds in EXT else _contig(ds, entity)
PD.NVAR.update(EXT)

if __name__ == '__main__':
    script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name='__main__')
