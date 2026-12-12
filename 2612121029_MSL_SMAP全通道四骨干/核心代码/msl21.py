"""MSL 补充（Step 21）：K1b（候选主线）与 K0（= 现主线 B5_14）在 MSL / SMAP 上的严格因果结果，对四基线计格。
python msl21.py MSL P-15 > summary_MSL.txt；python msl21.py SMAP T-3 > summary_SMAP.txt（实体 = 单个子序列，M2N2 的做法）
K0/K1b 由 B5_19_evid 导出离线重算（与 Step 19 的 212/240 完全同一脚本 timemem19.run_job）；基线严格轨道与 Step 16 strict_eval 同口径
（窗口末端评分；TimesNet 全部方法用逐样本选周期重跑，结果在 results/strict_tn；阈值为各方法验证分数的 (100−α) 分位）。"""
import os, sys, json, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); T = '/data/datasets/zpz/warehouse/TSA'
sys.path.insert(0, HERE); import msl_ext                                   # noqa: F401  给 B5_14 core.data 补 MSL（须在 timemem19 之前）
sys.path.insert(0, f'{T}/诊断/2612111654_时间记忆'); import timemem19 as TM  # noqa: E402
import strict_eval as SE                                                    # noqa: E402  （timemem19 已把 Step 16 目录加入路径）
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']; BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']; SEEDS = (0, 1, 2); ALPHAS = (0.5, 1.0, 5.0)
DS, ENT = sys.argv[1], sys.argv[2]
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)


def base_job(a):
    from sklearn.metrics import precision_recall_curve, auc
    from metrics import prf
    bb, seed = a; ds, ent = DS, ENT
    root = SE.STRICT if bb == 'TIMESNET' else SE.RES; tail = f'{ds}/{bb}/seed{seed}/{ent}'
    nd = f'{SE.RES}/NoTTA/{tail}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl_all = np.load(f'{nd}/point_labels.npy').astype(int); pl = pl_all[TM.WIN - 1:]
    sw = json.load(open(f'{SE.RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    nres = json.load(open(f'{root}/NoTTA/{tail}/result.json'))
    src = [('NoTTA', f'{root}/NoTTA/{tail}/test_scores.npy', {al: nres['thresholds'][str(al)] for al in ALPHAS})]
    for m in ('M2N2', 'CANDI', 'TAFAS'):
        for al in ALPHAS:
            d = f'{root}/{m}/{tail}/alpha{al}/{SE.TAGS[bb][m]}'
            src.append((m, f'{d}/test_scores_w_tta.npy', {al: json.load(open(f'{d}/result.json'))['threshold']}))
    rows, cache = [], {}
    for meth, f, thr in src:
        s = np.load(f).astype(np.float64); base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed, 分支=meth)
        if not np.isfinite(s).all():
            rows += [dict(base, alpha=al, diverged=1) for al in thr]; continue
        k = hashlib.md5(s.tobytes()).hexdigest()
        if k not in cache:
            p, r, _ = precision_recall_curve(wl, s); cache[k] = dict(win_AUPRC=float(auc(r, p)), **SE.pt_metrics(s, pl, sw, {}))
        m = cache[k]
        for al, t in thr.items():
            rows.append(dict(base, alpha=al, diverged=0, win_AUPRC=m['win_AUPRC'], **{'pt_AUC-ROC': m['AUC_ROC'], 'pt_VUS-PR': m['VUS_PR'], 'pt_F1@alpha': prf(s > t, pl)[2]}))
    return rows


def ours_job(a):
    bb, seed = a
    rows, seg, pos, sens = TM.run_job((DS, ENT, bb, seed, None))
    return rows, seg, sens


if __name__ == '__main__':
    jobs = [(bb, s) for bb in BBS for s in SEEDS]
    with Pool(12) as p:
        B = sum(p.map(base_job, jobs), []); O = p.map(ours_job, jobs)
    R = pd.DataFrame(sum([o[0] for o in O], [])); G = pd.DataFrame(sum([o[1] for o in O], [])); Z = pd.DataFrame(sum([o[2] for o in O], []))
    print('#### 0. 核对：K0 由导出重算 vs 导出分数（应为 0）'); print(R[['K0_vs_export_val', 'K0_vs_export_test', 'K0_score_vs_export']].max().to_string())
    ck = pd.DataFrame([json.load(open(f'{TM.EV}/{DS}/{bb}/seed{s}/{ENT}/check.json')) for bb, s in jobs])
    print('导出重建 vs B5_14 在线分数（相对误差最大）', ck[['recon_vs_run_test', 'recon_vs_run_val']].max().to_dict())
    R = R[R['分支'].isin(['K0', 'K1b'])].copy(); R['分支'] = R['分支'].map({'K0': 'B5_14(K0)', 'K1b': 'K1b'})
    D = pd.concat([pd.DataFrame(B), R], ignore_index=True)
    D.to_csv(f'{HERE}/逐运行指标_{DS}.csv', index=False)
    print('\n#### 1. 绝对指标（三种子平均；α=1，F1 为三 α 平均）')
    a1 = D[D.alpha == 1.0].groupby(['分支', '骨干'])[MP[:3]].mean()
    f1 = D.groupby(['分支', '骨干'])['pt_F1@alpha'].mean()
    tab = a1.join(f1); print(tab.round(4).unstack('骨干').to_string())
    print('-- 四骨干平均'); print(tab.groupby('分支').mean().round(4).to_string())
    print('-- 逐种子 窗口 AUPRC（四骨干平均）'); print(D[D.alpha == 1.0].groupby(['分支', '种子'])['win_AUPRC'].mean().unstack('种子').round(4).to_string())
    print('\n#### 2. 格子：4 骨干 × 4 指标 × 3 α = 48 格，对四基线中最好者（三种子平均）')
    gm = D.groupby(['分支', '骨干', 'alpha'])[MP].mean()
    best = pd.concat([gm.xs(b, level='分支') for b in BASE], keys=BASE).groupby(level=[1, 2]).max()
    for br in ('B5_14(K0)', 'K1b'):
        w = gm.xs(br, level='分支').reindex(best.index)[MP] > best[MP]
        print(f'{br}: {int(w.values.sum())}/48  按骨干', w.sum(1).groupby(level=0).sum().to_dict(), ' 按指标', w.sum().to_dict())
    for s in SEEDS:
        g = D[D['种子'] == s].groupby(['分支', '骨干', 'alpha'])[MP].mean(); bs = pd.concat([g.xs(b, level='分支') for b in BASE], keys=BASE).groupby(level=[1, 2]).max()
        print(f'种子 {s}:', {br: int((g.xs(br, level="分支").reindex(bs.index)[MP] > bs[MP]).values.sum()) for br in ('B5_14(K0)', 'K1b')})
    print('-- 每格最好基线是谁（计数）'); print(pd.concat([gm.xs(b, level='分支') for b in BASE], keys=BASE).stack().unstack(0).idxmax(1).value_counts().to_string())
    print('\n#### 3. K1b − K0（同一导出、同阈值规则）')
    u = R[R.alpha == 1.0].set_index(['骨干', '种子', '分支'])[['win_AUPRC', 'pt_VUS-PR', 'pt_AUC-ROC', '测试正常拒绝率']].unstack('分支')
    for m in ['win_AUPRC', 'pt_VUS-PR', 'pt_AUC-ROC', '测试正常拒绝率']:
        d = (u[(m, 'K1b')] - u[(m, 'B5_14(K0)')]).unstack('种子'); print(f'-- {m}'); print(d.round(4).to_string())
    if len(G):
        print('-- 段响应（全部段平均）', {k: round(G[f'{k}_K1b'].mean() - G[f'{k}_K0'].mean(), 4) for k in ('检出', '起始检出')})
    print('-- K0 虚拟批起点平移：平均授权翻转比', round(Z['授权翻转单元比'].mean(), 4), ' AUPRC 变化范围', round((Z.AUPRC - Z.AUPRC_原).min(), 4), round((Z.AUPRC - Z.AUPRC_原).max(), 4))
