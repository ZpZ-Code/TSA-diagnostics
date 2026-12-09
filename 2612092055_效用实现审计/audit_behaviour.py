"""任务五：U1 / U2 的实际决策行为（只读 Step 7 已有导出，不重跑）。

  python audit_behaviour.py        → 本目录 审计_决策行为.csv（每个（任务, 策略）一行）
测试期每批的 u（跟随器动作）与 a（振幅判决，含交叉授权扩宽）逐通道记录在 dec['test']；批类别由窗口标签决定：
全正常批（256 窗全为正常）/ 混合批（既有正常又有异常）/ 全异常批（256 窗全为异常）。公开数据集没有通道级标签，不做通道级归因。
  - P(u=1 | a=0)、P(u=1 | a=1)：源域学习 / 留出（src_raw）、验证流（dec['val']）、测试期（按批类别）；
  - a=0 占比：源域学习 / 留出、验证流、测试期；
  - 特征分布偏移：由 dec 可精确复原 10 维 U1 特征中的 8 维（振幅位置与批内趋势需要原始窗口，未复原），
    与源域学习样本比较：KS 距离、测试值落在学习集 [0.5%, 99.5%] 分位范围之外的比例；
  - U2 响应特征在测试期是否非零：off(m) ≠ off(l) 时才可能非零（off(m) = m − clip(m, lo_b, hi_b)），
    PatchTST / iTransformer 上即使 offset 不同，响应也只是浮点噪声（窗口归一化的平移不变性）。"""
import glob, os
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

T = '/data/datasets/zpz/warehouse/TSA'
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = f'{T}/results/A1/B5_9_cau/raw'
B = 256
NAMES = ['(l−m)/sd', '|l−m|/sd', '(l−prev)/sd', 'log(sd/sd0)', '振幅位置', 'a', 'l 位置', 'm 位置', '批内趋势', 'log(1+age)']
REBUILT = [0, 1, 2, 3, 5, 6, 7, 9]


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def pcond(u, a):
    u, a = np.asarray(u).ravel(), np.asarray(a).ravel()
    return (float(u[a == 0].mean()) if (a == 0).any() else np.nan, float(u[a == 1].mean()) if (a == 1).any() else np.nan, float((a == 0).mean()), int((a == 0).sum()))


def rebuild(Z):
    """由 val + test 的逐批决策记录复原测试期 8 维特征（顺序同 cau._features）"""
    lo, hi, sd0 = Z['lo_b'].numpy(), Z['hi_b'].numpy(), Z['sd0'].numpy()
    cen, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.05)
    allb = Z['dec']['val'] + Z['dec']['test']; nv = len(Z['dec']['val'])
    age = np.zeros_like(sd0); prev = None; feats = []
    for i, d in enumerate(allb):
        l, m, sd, a, u = (d[k].numpy() for k in ('lvl', 'm', 'sd', 'a', 'u'))
        if i >= nv:
            f = np.zeros((len(l), 10))
            f[:, 0] = (l - m) / sd; f[:, 1] = np.abs(l - m) / sd; f[:, 2] = (l - prev) / sd if prev is not None else 0
            f[:, 3] = np.log(sd / sd0); f[:, 5] = a; f[:, 6] = (l - cen) / hw; f[:, 7] = (m - cen) / hw; f[:, 9] = np.log1p(age)
            feats.append(symlog(f))
        age = np.where(u > 0, 0, age + 1); prev = l
    return np.concatenate(feats)


def offdiff(Z):
    lo, hi = Z['lo_b'].numpy(), Z['hi_b'].numpy()
    off = lambda m: m - np.minimum(np.maximum(m, lo), hi)
    return np.array([off(d['m'].numpy()) != off(d['lvl'].numpy()) for d in Z['dec']['test']])


def main():
    rows = []
    for f in sorted(glob.glob(f'{RAW}/*/*.pt')):
        pol = f.split('/')[-2]; name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]
        Z = torch.load(f, weights_only=False)
        wl = Z['labels'].astype(int); dec = Z['dec']['test']; nb = len(dec)
        U = np.stack([d['u'].numpy() for d in dec]); A = np.stack([d['a'].numpy() for d in dec])
        frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
        cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批'))
        r = dict(数据集=ds, 骨干=bb, 策略=pol, 测试批数=nb, 全正常批数=int((cls == '全正常批').sum()), 混合批数=int((cls == '混合批').sum()), 全异常批数=int((cls == '全异常批').sum()))
        p0, p1, z0, n0 = pcond(U, A)
        r.update({'测试 P(u=1|a=0)': p0, '测试 P(u=1|a=1)': p1, '测试 a=0 比例': z0, '测试 a=0 次数': n0})
        for c in ('全正常批', '混合批', '全异常批'):
            k = cls == c
            if k.any():
                p0, p1, z0, n0 = pcond(U[k], A[k])
                r.update({f'{c} 放行比例': float(U[k].mean()), f'{c} a=0 比例': z0, f'{c} P(u=1|a=0)': p0, f'{c} P(u=1|a=1)': p1, f'{c} a=0 次数': n0})
        Vd = Z['dec']['val']
        p0, p1, z0, n0 = pcond(np.stack([d['u'].numpy() for d in Vd]), np.stack([d['a'].numpy() for d in Vd]))
        r.update({'验证流 P(u=1|a=0)': p0, '验证流 P(u=1|a=1)': p1, '验证流 a=0 比例': z0, '验证流 a=0 次数': n0})
        if Z['src_raw'] is not None:
            for sp, nm in (('learn', '源域学习'), ('holdout', '源域留出')):
                D = Z['src_raw'][sp]
                p0, p1, z0, n0 = pcond((D['yhat'] > 0).numpy().astype(float), D['a'].numpy())
                r.update({f'{nm} P(u=1|a=0)': p0, f'{nm} P(u=1|a=1)': p1, f'{nm} a=0 比例': z0, f'{nm} a=0 次数': n0})
            Fl = np.round(Z['src_raw']['learn']['f'].numpy().astype(np.float64), 4); Ft = np.round(rebuild(Z).astype(np.float32).astype(np.float64), 4)   # 源域样本为 float32：统一精度后再比较离散特征
            for i in REBUILT:
                q0, q1 = np.quantile(Fl[:, i], [0.005, 0.995])
                r[f'特征偏移KS {NAMES[i]}'] = float(ks_2samp(Fl[:, i], Ft[:, i]).statistic)
                r[f'测试超出学习支持比例 {NAMES[i]}'] = float(((Ft[:, i] < q0) | (Ft[:, i] > q1)).mean())
            # 复原核对：源域学习特征的第 5 维（a）与 src_raw['a'] 一致性已由构造保证；这里核对测试期 a 列与 dec 一致
            assert np.allclose(Ft[:, 5], symlog(A.reshape(-1)), atol=1e-4), 'a 列复原不一致'
            if pol == 'U2':
                fr = Z['src_raw']['learn']['f'].numpy()[:, 10]; fh = Z['src_raw']['holdout']['f'].numpy()[:, 10]
                od = offdiff(Z)
                r.update({'U2 响应非零比例 源域学习(|值|>1e-4)': float((np.abs(fr) > 1e-4).mean()), 'U2 响应非零比例 源域留出': float((np.abs(fh) > 1e-4).mean()),
                          'U2 测试期 offset 不同（响应可能非零）的通道×批比例': float(od.mean()),
                          'U2 响应 |值| 源域学习 q99': float(np.quantile(np.abs(fr), 0.99)), 'U2 响应 |值| 源域学习 最大': float(np.abs(fr).max())})
        rows.append(r)
    pd.DataFrame(rows).to_csv(f'{HERE}/审计_决策行为.csv', index=False)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
