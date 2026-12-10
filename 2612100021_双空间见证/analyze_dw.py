"""Step 11 在线对照分析：python analyze_dw.py → 逐任务指标.csv、逐任务见证分量与授权.csv
  S0 = 原 B5_8+G2（复用 results/A1/B5_12_rankwit/raw/D0，同一实现）；S1 / S2 = results/A1/B5_13_dualwit/raw/{S1,S2}。
  逐任务指标.csv           每个（任务, 变体, α）一行：主表口径点级指标、误报率 / 检出率、召回@误报1%、持续段四分段超验证 99 分位比例。
  逐任务见证分量与授权.csv 每个（任务, 变体）一行：S1 与 S0 的等价核对（逐窗口授权是否完全相同、分数相对差）；
                           见证分量 rank / ref / cross / orig 的窗口分数中位数（验证流 = 正常源域；测试正常窗；测试异常窗），
                           交叉项为负（= 抵消）的逐点比例；保序流学习授权（按批类别 / 持续段内 / 含平坦通道的全异常批）；
                           正常对齐（正常窗 R / 未适应 R0）、持续段 R / R0 四分段；阈值；见证计算耗时。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
SRC = {'S0': f'{T}/results/A1/B5_12_rankwit/raw/D0', 'S1': f'{T}/results/A1/B5_13_dualwit/raw/S1', 'S2': f'{T}/results/A1/B5_13_dualwit/raw/S2'}
sys.path.insert(0, f'{T}/benchmark/code')
ALPHAS = (0.5, 1.0, 5.0); B = 256


def task(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb = args
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    A = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)
    R0 = torch.cat([b['r0'] for b in A['rec']['test']]).double().mean(1).numpy()
    Z = {v: torch.load(f'{d}/{ds}_{ent}_{bb}.pt', weights_only=False) for v, d in SRC.items() if os.path.isfile(f'{d}/{ds}_{ent}_{bb}.pt')}
    wl = Z['S0']['labels'].astype(int); nrm, ano = wl == 0, wl == 1
    nb = int(np.ceil(len(wl) / B)); frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
    cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批')); wcls = np.repeat(cls, B)[:len(wl)]
    flatb = np.repeat(np.array(Z['S0']['flat']) > 0, B)[:len(wl)]
    dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
    segs = [(a, b) for a, b in zip(st, en) if b - a >= 512]
    inseg = np.zeros(len(wl), bool)
    for a, b in segs:
        inseg[a:b] = True
    mrows, srows = [], []
    Rn0 = np.median(Z['S0']['R_test'].double().numpy()[nrm])
    for v, z in Z.items():
        s, val = z['test'].astype(np.float64), z['val'].astype(np.float64)
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        seg = {}
        if segs:
            t99 = np.percentile(val, 99)
            for j in range(4):
                seg[f'持续段第{j + 1}四分段超验证99比例'] = float(np.mean([(s[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]] > t99).mean() for a, b in segs]))
        base = dict(数据集=ds, 骨干=bb, 变体=v, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                    **{'召回@误报1%': float((s[ano] > np.quantile(s[nrm], 0.99)).mean())}, 持续段数=len(segs), **seg)
        for al in ALPHAS:
            thr = float(np.percentile(val, 100 - al))
            mrows.append(dict(**base, alpha=al, 点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean())))
        au = z['auth'].numpy().astype(float); Rt = z['R_test'].double().numpy()
        r = dict(数据集=ds, 骨干=bb, 变体=v, τ=z['tau'], 授权比例=float(au.mean()),
                 **{f'授权比例_{c}': float(au[wcls == c].mean()) if (wcls == c).any() else np.nan for c in ('全正常批', '混合批', '全异常批')},
                 授权比例_持续段内=float(au[inseg].mean()) if inseg.any() else np.nan,
                 授权比例_含平坦通道批_全异常=float(au[flatb & (wcls == '全异常批')].mean()) if (flatb & (wcls == '全异常批')).any() else np.nan,
                 正常窗R中位比_相对S0=float(np.median(Rt[nrm]) / Rn0), 正常窗R中位比_相对未适应R0=float(np.median(Rt[nrm] / np.maximum(R0[nrm], 1e-12))))
        if segs:
            for j in range(4):
                q = lambda a, b: np.linspace(a, b, 5).astype(int)
                r[f'持续段第{j + 1}四分段_R中位比_相对R0'] = float(np.mean([np.median(Rt[q(a, b)[j]:q(a, b)[j + 1]] / np.maximum(R0[q(a, b)[j]:q(a, b)[j + 1]], 1e-12)) for a, b in segs]))
        if v in ('S1', 'S2'):
            r.update(S1与S0逐窗口授权完全相同=bool((z['auth'] == Z['S0']['auth']).all()) if v == 'S1' else np.nan,
                     与S0授权不同的窗口数=int((z['auth'] != Z['S0']['auth']).sum()),
                     分数与S0最大相对差=float(np.max(np.abs(s - Z['S0']['test']) / (np.abs(Z['S0']['test']) + 1e-6))),
                     验证分数与S0最大绝对差=float(np.max(np.abs(val - Z['S0']['val']))),
                     分解最大相对差=z['decomp_err'], 原阈值τ0=z['tau0'], 见证计算秒=z['t_wit'])
            for k in ('rank', 'ref', 'cross', 'orig'):
                x = z[k].double().numpy(); vc = z['val_comp'][k].double().numpy()
                r[f'{k}_中位_验证流'] = float(np.median(vc)); r[f'{k}_中位_测试正常'] = float(np.median(x[nrm])); r[f'{k}_中位_测试异常'] = float(np.median(x[ano])) if ano.any() else np.nan
            r['交叉项为负比例_验证流'] = float(z['val_comp']['cross_neg'].double().mean())
            r['交叉项为负比例_测试正常'] = float(z['cross_neg'].double().numpy()[nrm].mean()); r['交叉项为负比例_测试异常'] = float(z['cross_neg'].double().numpy()[ano].mean()) if ano.any() else np.nan
            r['抵消与交叉项为负一致'] = bool(torch.equal(z['cancel'], z['cross_neg']))
        srows.append(r)
    return mrows, srows


def main():
    tasks = []
    for f in sorted(glob.glob(f'{SRC["S0"]}/*.pt')):
        name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
        tasks.append((ds, ent, bb))
    with Pool(int(os.environ.get('W', 20))) as p:
        res = p.map(task, tasks)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(f'{HERE}/逐任务指标.csv', index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(f'{HERE}/逐任务见证分量与授权.csv', index=False)
    print('tasks', len(tasks))


if __name__ == '__main__':
    main()
