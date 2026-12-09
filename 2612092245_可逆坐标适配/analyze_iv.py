"""Step 9 分析（两个阶段）：python analyze_iv.py → 逐任务指标.csv、逐任务近似误差.csv（列"损失"区分轨迹）
  轨迹：局部损失 = B5_8+G2 原样（第一阶段，raw/）；精确损失 = 保序流损失换成精确逆变换误差的独立轨迹（第二阶段，raw_exactloss/）。
  评分：T0 = R_local + E，T1 = R_exact + E；阈值各自取本分支验证分数的 (100−α) 分位。2×2 = 损失 × 评分。
  逐任务指标.csv    每个（任务, 分支, α）一行：主表口径点级 AUROC / AUPRC / VUS-PR / F1@α，窗口误报率 / 检出率、召回@误报1%，
                    持续异常段（≥ 512 窗）四分段超验证 99 分位比例。
  逐任务近似误差.csv 每个任务一行：R_exact / R_local（窗口、通道平均后）在正常 / 异常窗口的分位数，偏差 > 10% 的窗口比例，
                    重构值跨段比例（有效时间范围内全部元素），持续段内的 R_exact / R_local，核对量、往返误差、斜率范围、计时。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAWS = {'局部损失': f'{T}/results/A1/B5_11_invadapt/raw', '精确损失': f'{T}/results/A1/B5_11_invadapt/raw_exactloss'}
sys.path.insert(0, f'{T}/benchmark/code')
ALPHAS = (0.5, 1.0, 5.0)


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else np.nan


def task(arg):
    from metrics import point_scores, get_metrics, prf
    loss, f = arg
    name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
    Z = torch.load(f, weights_only=False)
    g = lambda k: Z[k].double().numpy()
    S = {'T0': (g('R_local_test') + g('E_test'), g('R_local_val') + g('E_val')), 'T1': (g('R_exact_test') + g('E_test'), g('R_exact_val') + g('E_val'))}
    wl = Z['labels'].astype(int); nrm, ano = wl == 0, wl == 1
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    ref = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)['test']
    on = Z['test'].astype(np.float64)
    dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
    segs = [(a, b) for a, b in zip(st, en) if b - a >= 512]
    rows = []
    for k, (s, v) in S.items():
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        seg = {}
        if segs:
            t99 = np.percentile(v, 99)
            for j in range(4):
                seg[f'持续段第{j + 1}四分段超验证99比例'] = float(np.mean([(s[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]] > t99).mean() for a, b in segs]))
        base = dict(损失=loss, 数据集=ds, 骨干=bb, 分支=k, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                    **{'召回@误报1%': float((s[ano] > np.quantile(s[nrm], 0.99)).mean())}, 持续段数=len(segs), **seg)
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            rows.append(dict(**base, alpha=al, 点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean())))
    Rl, Rx, cr = g('R_local_test'), g('R_exact_test'), g('cross_test')
    ratio = Rx / np.maximum(Rl, 1e-12)
    r = dict(损失=loss, 数据集=ds, 骨干=bb,
             在线分数与Step5最大相对差=float(np.max(np.abs(on - ref) / (np.abs(ref) + 1e-6))),
             T0重组与在线分数最大相对差=float(np.max(np.abs(S['T0'][0] - on) / (np.abs(on) + 1e-6))),
             验证段_恒等流_Rexact与Rlocal最大相对差=float(np.max(np.abs(g('R_exact_val') - g('R_local_val')) / (g('R_local_val') + 1e-12))),
             验证段跨段比例=float(g('cross_val').mean()), 测试段跨段比例_正常窗=float(cr[nrm].mean()), 测试段跨段比例_异常窗=float(cr[ano].mean()) if ano.any() else np.nan,
             **{f'比值_{c}_{p}': q(ratio[msk], pv) for c, msk in (('正常', nrm), ('异常', ano)) for p, pv in (('q05', .05), ('q50', .5), ('q95', .95))},
             偏差超10pct窗口比例_正常=float((np.abs(ratio[nrm] - 1) > 0.1).mean()), 偏差超10pct窗口比例_异常=float((np.abs(ratio[ano] - 1) > 0.1).mean()) if ano.any() else np.nan,
             R_exact均值比R_local均值_正常=float(Rx[nrm].mean() / Rl[nrm].mean()), R_exact均值比R_local均值_异常=float(Rx[ano].mean() / Rl[ano].mean()) if ano.any() else np.nan,
             往返误差最大=max(max(c['roundtrip_batch'], c['roundtrip_extrap']) for c in Z['checks']),
             斜率最小=min(c['slope_min'] for c in Z['checks']), 斜率最大=max(c['slope_max'] for c in Z['checks']),
             计时_Rexact额外秒=float(Z['t_extra']), 计时_原评分秒=float(Z['t_local']), 持续段数=len(segs))
    for j in range(4):
        if segs:
            r[f'持续段第{j + 1}四分段_比值中位'] = float(np.mean([np.median(ratio[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]]) for a, b in segs]))
    return rows, [r]


def main():
    fs = [(k, f) for k, d in RAWS.items() for f in sorted(glob.glob(f'{d}/*.pt'))]
    with Pool(int(os.environ.get('W', 20))) as p:
        res = p.map(task, fs)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(f'{HERE}/逐任务指标.csv', index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(f'{HERE}/逐任务近似误差.csv', index=False)
    print('tasks', len(fs))


if __name__ == '__main__':
    main()
