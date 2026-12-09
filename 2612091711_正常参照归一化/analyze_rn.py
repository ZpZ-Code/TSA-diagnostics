"""正常参照归一化（Step 6）分析：由 results/refnorm_2612091711/raw/*.pt 生成本目录三个数据文件。

  python analyze_rn.py
  逐任务指标.csv   每个（任务, 分支, α）一行。分支 N0（= R0）、N1、N2，参照 R2+E（B5_8 完整路径 + G2 水平证据）。
                   验证分数均值 / 中位数及其与 N0 之比；阈值 = 本分支验证分数 (100−α) 分位；测试正常窗口误报率、异常窗口检出率；
                   主表口径点级 AUROC / AUPRC / VUS-PR / F1@α；固定误报率 1% / 5% 下的窗口召回（事后诊断）；
                   水平分组（事后诊断，用测试标签）：异常 / 正常窗口按"窗口水平超出 B5_8 跟随器正常带"（dl² > 0，任一通道）分两组，
                   各组在误报率 1% 下的召回、α=1 阈值下的误报率；核对量。
  探针响应.csv     每个（任务, 组, 平移方式, δ）一行：被平移通道误差的窗口均值（再取通道中位数）、相对 δ=0 的倍数、
                   水平敏感系数 κ = (e(δ) − e(0)) / δ²（通道中位数；κ = 1 ≈ 骨干把平移量完整留在残差里，κ = 0 ≈ 完全不变）。
  逐任务轨迹.csv   归一化偏移 u = (μ_w − μ_ref) / σ_w 的分布（骨干实际看到的偏离，|u| 逐窗口取通道中位数后的分位数），
                   以及持续异常段（≥ 512 个连续异常窗口）按四分段的 N0、N1、N2 中位数与 N1/N0、N2/N0。
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/refnorm_2612091711/raw'
sys.path.insert(0, f'{T}/诊断/2612091358_评分授权解耦'); sys.path.insert(0, f'{T}/benchmark/code')
ALPHAS = (0.5, 1.0, 5.0)
OR = ['N0', 'N1', 'N2', 'R2+E']


def parts(rec, ph):
    import decouple as DC
    o = {k: [] for k in ('n0', 'n1', 'n2', 'r', 'E', 'dl2', 'u1', 'u2')}
    for b in rec[ph]:
        a_s = DC.g2_authorisation(b['amps'], b['n_excl'], b['vlo'], b['vhi'], b['prev'], b['r'].shape[0])
        for k in ('n0', 'n1', 'n2', 'r', 'dl2', 'u1', 'u2'):
            o[k].append(b[k])
        o['E'].append((1 - a_s) * b['dl2'])
    return {k: torch.cat(v).double().numpy() for k, v in o.items()}


def branches(P):
    return {'N0': P['n0'].mean(1), 'N1': P['n1'].mean(1), 'N2': P['n2'].mean(1), 'R2+E': (P['r'] + P['E']).mean(1)}


def rec_at(s, pos, neg, p):
    return float((s[pos] > np.quantile(s[neg], 1 - p)).mean()) if pos.any() and neg.any() else np.nan


def task(f):
    from metrics import point_scores, get_metrics, prf
    name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
    Z = torch.load(f, weights_only=False); wl = Z['labels'].astype(int)
    Pv, Pt = parts(Z['rec'], 'val'), parts(Z['rec'], 'test')
    V, S = branches(Pv), branches(Pt)
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    nt = np.load(f'{nd}/test_scores.npy').astype(np.float64)
    chk = dict(N0与NoTTA相关=float(np.corrcoef(S['N0'], nt)[0, 1]), N0与NoTTA最大相对差=float(np.max(np.abs(S['N0'] - nt) / (np.abs(nt) + 1e-6))),
               R2加E与在线分数最大相对差=float(np.max(np.abs(S['R2+E'] - Z['test']) / (np.abs(Z['test']) + 1e-6))),
               **{f'单测{k}': v for k, v in Z['tests'].items()})
    nrm, ano = wl == 0, wl == 1
    lev = (Pt['dl2'] > 0).any(1)                                        # 窗口水平超出跟随器正常带（任一通道）
    rows = []
    for k in OR:
        s, v = S[k], V[k]
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        base = dict(数据集=ds, 骨干=bb, 分支=k, 验证均值=float(v.mean()), 验证中位数=float(np.median(v)),
                    验证均值比N0=float(v.mean() / V['N0'].mean()), 验证中位数比N0=float(np.median(v) / np.median(V['N0'])),
                    测试正常中位数比N0=float(np.median(s[nrm]) / np.median(S['N0'][nrm])),
                    点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                    **{f'召回@误报{int(p * 100)}%': rec_at(s, ano, nrm, p) for p in (0.01, 0.05)},
                    水平偏离异常窗比例=float(lev[ano].mean()), 水平偏离正常窗比例=float(lev[nrm].mean()),
                    **{'水平偏离异常_召回@误报1%': rec_at(s, ano & lev, nrm, 0.01), '非水平偏离异常_召回@误报1%': rec_at(s, ano & ~lev, nrm, 0.01)})
        thr1 = float(np.percentile(v, 99))
        base.update(水平偏离正常_误报率α1=float((s[nrm & lev] > thr1).mean()) if (nrm & lev).any() else np.nan,
                    非水平偏离正常_误报率α1=float((s[nrm & ~lev] > thr1).mean()) if (nrm & ~lev).any() else np.nan)
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            rows.append(dict(**base, alpha=al, 阈值=thr, 点F1_alpha=prf(ps > thr, pl)[2],
                             误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean()), **chk))
    # 探针
    prow = []
    sh = np.array(Z['shifts']); i0 = int(np.where(sh == 0)[0][0])
    e00 = {md: Z['probe']['N0'][md][i0].numpy() for md in ('all', 'one')}
    for g, d in Z['probe'].items():
        for md in ('all', 'one'):
            E = d[md].numpy()                                               # (S, C)
            for si, dv in enumerate(sh):
                kap = (E[si] - E[i0]) / dv ** 2 if dv != 0 else np.full(E.shape[1], np.nan)
                prow.append(dict(数据集=ds, 骨干=bb, 组=g, 平移方式={'all': '全部通道同时', 'one': '单通道'}[md], δ=float(dv),
                                 误差_通道中位数=float(np.median(E[si])), 相对本组δ0倍数_通道中位数=float(np.median(E[si] / np.maximum(E[i0], 1e-12))),
                                 相对N0δ0倍数_通道中位数=float(np.median(E[si] / np.maximum(e00[md], 1e-12))),
                                 κ_通道中位数=float(np.nanmedian(kap)) if dv != 0 else np.nan,
                                 κ_通道q10=float(np.nanquantile(kap, 0.1)) if dv != 0 else np.nan, κ_通道q90=float(np.nanquantile(kap, 0.9)) if dv != 0 else np.nan))
    # 归一化偏移分布与持续段
    trow = []
    U = dict(探针验证窗={'u1': Z['probe_u']['u1'].numpy(), 'u2': Z['probe_u']['u2'].numpy()},
             验证全段={'u1': Pv['u1'], 'u2': Pv['u2']}, 测试正常={'u1': Pt['u1'][nrm], 'u2': Pt['u2'][nrm]}, 测试异常={'u1': Pt['u1'][ano], 'u2': Pt['u2'][ano]})
    for where, d in U.items():
        for k, x in d.items():
            if len(x) == 0:
                continue
            a = np.median(np.abs(x), 1)
            trow.append(dict(数据集=ds, 骨干=bb, 类别='归一化偏移|u|', 范围=where, 量={'u1': 'N1：(μw−μ训练)/σw', 'u2': 'N2：(μw−m)/σw'}[k],
                             q10=float(np.quantile(a, .1)), q50=float(np.median(a)), q90=float(np.quantile(a, .9)), 大于3比例=float((a > 3).mean())))
    n0, n1, n2 = S['N0'], S['N1'], S['N2']
    dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
    for si, (a, b) in enumerate([(a, b) for a, b in zip(st, en) if b - a >= 512]):
        q = np.linspace(a, b, 5).astype(int)
        for j in range(4):
            sl = slice(q[j], q[j + 1])
            trow.append(dict(数据集=ds, 骨干=bb, 类别=f'持续段{si}（{b - a} 窗）', 范围=f'第{j + 1}四分段',
                             N0中位数=float(np.median(n0[sl])), N1中位数=float(np.median(n1[sl])), N2中位数=float(np.median(n2[sl])),
                             N1比N0中位数=float(np.median(n1[sl] / np.maximum(n0[sl], 1e-12))), N2比N0中位数=float(np.median(n2[sl] / np.maximum(n0[sl], 1e-12))),
                             N1超验证99分位比例=float((n1[sl] > np.percentile(V['N1'], 99)).mean()),
                             N2超验证99分位比例=float((n2[sl] > np.percentile(V['N2'], 99)).mean()),
                             N0超验证99分位比例=float((n0[sl] > np.percentile(V['N0'], 99)).mean())))
    return rows, prow, trow


def main():
    fs = sorted(glob.glob(f'{RAW}/*.pt'))
    with Pool(10) as p:
        res = p.map(task, fs)
    for i, fn in enumerate(('逐任务指标.csv', '探针响应.csv', '逐任务轨迹.csv')):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(f'{HERE}/{fn}', index=False)
    print('tasks', len(fs))


if __name__ == '__main__':
    main()
