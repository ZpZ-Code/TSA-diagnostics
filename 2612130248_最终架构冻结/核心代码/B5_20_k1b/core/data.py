"""数据管线（与基准评测、各基线完全相同）。

- 训练集最后 20% 作验证集；SWaT 切分后按 5 取中位数降采样；
- StandardScaler 只在训练集上拟合；
- 窗口长 10、步长 1，窗口内任一点异常即窗口异常；
- 输入窗更长的骨干（PatchTST、iTransformer 为 100）：第 i 个基准窗口由"以这 10 个点结尾"的长窗口表示，
  开头不足的上下文取验证集或训练集末尾，窗口数与标签和基准完全一致（这是基准管线本身的做法，各基线共用，本版本不改）。
- MSL、SMAP（扩展泛化验证，12-13 并入；与 诊断/2612112244_MSL补充/msl_ext.py 及基准管线 run_entity.py 的读取逐行相同）：
  实体名为子序列（如 P-15）时只读该子序列（逐通道协议，M2N2 / telemanom 口径）；实体名 = 数据集名时按通道名排序首尾拼接。
  这两个集无法证明测试段紧接训练段，test_continues_train = False。
- 现场集（V1_PERCH 指向的目录，每个序列一个 npz：X (T, C)、labels (T, C)）：前一半为训练（再 80/20 切出验证），后一半为测试。
  与 B5_00_wip/a5/data.py 中的同名分支逐行相同。

test_continues_train()：按数据文件自身的时间列判断测试段是否紧接训练段（见函数说明），供方法决定测试流的历史能否接上验证段尾部。
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

DATA = os.environ.get('BCODE_DATA', '/data/datasets/zpz/warehouse/TSA/data/03_Public')
NVAR = {'SMD': 38, 'PSM': 25, 'SWaT': 51, 'GECCO': 9, 'PUMP': 44, 'MSL': 55, 'SMAP': 25}
EXT = ('MSL', 'SMAP')
WIN = 10
TRAIN_RATIO = 0.8
PERCH_DIR = os.environ.get('V1_PERCH', '/data/datasets/zpz/warehouse/TSA/data/06_PerChannel')
PERCH = json.load(open(f'{PERCH_DIR}/meta.json')) if os.path.isfile(f'{PERCH_DIR}/meta.json') else {}
NVAR.update({k: v['n_var'] for k, v in PERCH.items()})


def _part(ds, part):
    d = pd.read_parquet(f'{DATA}/{ds}/{part}/data.parquet')
    y = pd.read_parquet(f'{DATA}/{ds}/{part}/labels.parquet')['label'].to_numpy().astype(int)
    return d.iloc[:, 1:].to_numpy(np.float64), y


def _files(ds, entity):
    return (f'{entity}_train', f'{entity}_test') if ds == 'SMD' else ('train', 'test')


def load_raw(ds, entity):
    if ds in PERCH:
        z = np.load(f'{PERCH_DIR}/{ds}.npz')
        X, lab = z['X'], z['labels']
        h = len(X) // 2
        tr, te, y = X[:h], X[h:], (lab[h:] == 1).any(1).astype(int)
    elif ds in ('SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP'):
        a, b = _files(ds, entity)
        tr, _ = _part(ds, a); te, y = _part(ds, b)
        if ds == 'PSM':
            tr, te = np.nan_to_num(tr), np.nan_to_num(te)
    elif ds in EXT:
        if entity != ds:
            tr, _ = _part(ds, f'{entity}_train'); te, y = _part(ds, f'{entity}_test')
        else:
            chans = sorted(p[:-6] for p in os.listdir(f'{DATA}/{ds}') if p.endswith('_train'))
            trs, tes, ys = [], [], []
            for c in chans:
                a, _ = _part(ds, f'{c}_train'); b, yy = _part(ds, f'{c}_test')
                trs.append(a); tes.append(b); ys.append(yy)
            tr, te, y = np.concatenate(trs), np.concatenate(tes), np.concatenate(ys)
    else:
        raise ValueError(ds)
    return tr.astype(np.float32), te.astype(np.float32), y


def test_continues_train(ds, entity):
    """测试段是否紧接训练段（同一条记录，中间没有缺口）。验证段是训练段最后 20%，所以这等价于"测试紧接验证"。
    - 现场集：同一条序列对半切分，按构造连续 → True。
    - 公开集：读训练、测试数据文件第一列（时间列，管线中被丢弃），满足下列之一即连续：
        (a) 测试首个时间 = 训练末个时间 + 训练段的采样步长；
        (b) 测试首个时间 = 训练末个时间，且两行数据完全相同（同一观测在两个文件中各记一次）。
      否则（例如两段各自从 0 编号）无法证明连续 → False。"""
    if ds in PERCH:
        return True
    if ds in EXT:
        return False
    a, b = _files(ds, entity)
    ta = pd.read_parquet(f'{DATA}/{ds}/{a}/data.parquet'); tb = pd.read_parquet(f'{DATA}/{ds}/{b}/data.parquet')
    t0, t1 = ta.iloc[:, 0], tb.iloc[:, 0]
    step = t0.diff().dropna().mode().iloc[0]
    if t1.iloc[0] == t0.iloc[-1] + step:
        return True
    if t1.iloc[0] == t0.iloc[-1]:
        ra, rb = ta.iloc[-1, 1:].to_numpy(np.float64), tb.iloc[0, 1:].to_numpy(np.float64)
        return bool(np.array_equal(np.nan_to_num(ra, nan=np.inf), np.nan_to_num(rb, nan=np.inf)))
    return False


def downsample(data, rate):
    n = data.shape[0] // rate
    if data.ndim == 1:
        return np.median(data[:n * rate].reshape(n, rate), axis=1).astype(data.dtype)
    return np.median(data[:n * rate].reshape(n, rate, data.shape[1]), axis=1).astype(data.dtype)


def windows(arr, win=WIN):
    """(T, C) 数组 -> (T - win + 1, win, C) 的 float32 张量（视图，不复制）"""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return t.unfold(0, win, 1).permute(0, 2, 1)


def load_entity(ds, entity, win=WIN):
    """返回 dict(train, val, test: (N, L, C) 窗口；test_labels: (N,) 窗口标签)"""
    tr, te, y = load_raw(ds, entity)
    n = int(len(tr) * TRAIN_RATIO)
    va, tr = tr[n:].copy(), tr[:n]
    if ds == 'SWaT':
        tr, va, te, y = downsample(tr, 5), downsample(va, 5), downsample(te, 5), downsample(y, 5)
    sc = StandardScaler().fit(tr)
    tr, va, te = sc.transform(tr), sc.transform(va), sc.transform(te)
    y = np.squeeze(y).astype(int)
    wl = np.lib.stride_tricks.sliding_window_view(y, WIN).max(axis=1).astype(int)
    if win > WIN:
        ctx = win - WIN
        return dict(train=windows(tr, win), val=windows(np.concatenate([tr[-ctx:], va]), win),
                    test=windows(np.concatenate([np.concatenate([tr, va])[-ctx:], te]), win), test_labels=wl)
    return dict(train=windows(tr), val=windows(va), test=windows(te), test_labels=wl)
