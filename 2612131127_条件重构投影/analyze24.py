"""Step 24 阶段一分析：python analyze24.py > 阶段一.txt（另写 阶段一_逐运行.csv）
五种评分各用自己的验证分数取 (100−α) 分位阈值（不复用 C1 的阈值）。
指标：窗口 AUPRC、点 AUROC、点 VUS-PR（排序指标，与 α 无关）；点 F1@α（三 α 平均）；窗口 Recall@FPR1%；
     起始响应 / 末段响应（无阈值）：窗口分数在测试正常窗口分数中的分位（0–1），
       起始 = 每个异常段前 min(10, 段长) 个窗口的平均；末段 = 长度 ≥ 256 个窗口（≥ 1 批）的段的后一半窗口的平均；再对段平均。
       另报 α=1 阈值下的检出率（起始 / 末段）。
机制诊断（按测试窗口标签分正常 / 异常；单元 = 窗口 × 通道）：见 diag()。
采纳筛选（第七节）只看 20 个代表任务；MSL/SMAP 压力测试只用于理解投影行为。"""
import json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); RES = f'{T}/results'
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
ALPHAS = (0.5, 1.0, 5.0); WIN = 10
BR = ['C0', 'C1', 'C2', 'D0', 'D1', 'NoTTA']
NAME = {'C0': 'C0 R', 'C1': 'C1 R+E', 'C2': 'C2 S_CP', 'D0': 'D0 E', 'D1': 'D1 NoTTA+E', 'NoTTA': 'NoTTA'}
PUB = ['GECCO', 'PUMP', 'SMD', 'PSM', 'SWaT']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400)


def segs(y):
    d = np.diff(np.r_[0, y.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def job(path):
    from sklearn.metrics import precision_recall_curve, auc, roc_curve
    import strict_eval as SE
    from metrics import prf
    ds, bb, sd, ent = path.split('/')[-4], path.split('/')[-3], int(path.split('/')[-2][4:]), path.split('/')[-1][:-4]
    NOT = f'{RES}/strict_tn/NoTTA' if bb == 'TIMESNET' else f'{RES}/NoTTA'
    z = np.load(path); info = json.load(open(path[:-4] + '.json'))
    nd = f'{NOT}/{ds}/{bb}/seed{sd}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    assert len(wl) == len(z['test_C1']) == len(pl), (len(wl), len(z['test_C1']), len(pl))
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    C = int(z['n_var']); base = dict(集=ds, 实体=ent, 骨干=bb, 种子=sd)
    rows = []
    S_ = {b: z[f'test_{b}'].astype(np.float64) for b in BR}
    for b in BR:
        s, sv = S_[b], z[f'val_{b}'].astype(np.float64)
        thr = {al: np.percentile(sv, 100 - al) for al in ALPHAS}
        p, r, _ = precision_recall_curve(wl, s); fpr, tpr, _ = roc_curve(wl, s); pm = SE.pt_metrics(s, pl, sw, {})
        nrm = np.sort(s[pl == 0]); pct = np.searchsorted(nrm, s, 'right') / max(len(nrm), 1)
        on, late, on_d, late_d = [], [], [], []
        for a0, a1 in segs(pl):
            k = min(10, a1 - a0); on.append(pct[a0:a0 + k].mean()); on_d.append((s[a0:a0 + k] > thr[1.0]).mean())
            if a1 - a0 >= 256:
                h = (a0 + a1) // 2; late.append(pct[h:a1].mean()); late_d.append((s[h:a1] > thr[1.0]).mean())
        rows.append(dict(base, 分支=b, win_AUPRC=float(auc(r, p)), pt_AUROC=pm['AUC_ROC'], pt_VUS_PR=pm['VUS_PR'],
                         F1=float(np.mean([prf(s > thr[al], pl)[2] for al in ALPHAS])), **{f'F1@{al}': prf(s > thr[al], pl)[2] for al in ALPHAS},
                         R_FPR1=float(np.interp(0.01, fpr, tpr)), 起始响应=float(np.mean(on)) if on else np.nan, 末段响应=float(np.mean(late)) if late else np.nan,
                         起始检出=float(np.mean(on_d)) if on_d else np.nan, 末段检出=float(np.mean(late_d)) if late_d else np.nan, 长段数=len(late),
                         测试正常误报_α1=float((s[wl == 0] > thr[1.0]).mean())))
    # ---- 机制诊断 ----
    d = dict(base, 通道=C, 窗口=len(wl), 异常窗口比例=float(wl.mean()))
    t = lambda k: z[f'test_{k}'].astype(np.float64)
    R, Rl, Rc = t('C0'), t('Rlev'), t('Rcen')
    d['Rlev+Rcen−R_相对最大'] = float((np.abs(Rl + Rc - R) / np.maximum(np.abs(R), 1e-12)).max())
    D = S_['C2'] - S_['C1']
    for nm, msk in (('正常', wl == 0), ('异常', wl == 1)):
        n = max(int(msk.sum()), 1) * C
        d[f'{nm}_水平残差占比'] = float(Rl[msk].sum() / max(R[msk].sum(), 1e-300))
        d[f'{nm}_水平残差占比_窗口中位'] = float(np.median(Rl[msk] / np.maximum(R[msk], 1e-300))) if msk.any() else np.nan
        for k, lab in (('n_rej', 'K1b拒绝'), ('n_outv', '重构水平在带外'), ('n_outw', '观测水平在带外'), ('n_rej_outw', 'E>0'),
                       ('n_act', '投影生效'), ('n_act_win', '投影生效且E=0'), ('n_inc', 'S_CP>R+E'), ('n_dec', 'S_CP<R+E')):
            d[f'{nm}_{lab}'] = float(z[f'test_{k}'][msk].astype(np.int64).sum() / n)
        act = z['test_n_act'][msk].astype(np.int64).sum()
        d[f'{nm}_生效单元平均修正量'] = float(z['test_corr_abs'][msk].astype(np.float64).sum() / max(act, 1))
        d[f'{nm}_修正移向观测水平比例'] = float(z['test_corr_to_w'][msk].astype(np.int64).sum() / max(act, 1))
        d[f'{nm}_投影减少的水平残差'] = float(t('lev_cut')[msk].mean()) if msk.any() else np.nan
        d[f'{nm}_投影增加的水平残差'] = float(t('lev_add')[msk].mean()) if msk.any() else np.nan
        d[f'{nm}_E均值'] = float(t('D0')[msk].mean()) if msk.any() else np.nan
        d[f'{nm}_Δ均值'] = float(D[msk].mean()) if msk.any() else np.nan
        d[f'{nm}_Δ相对C1'] = float(D[msk].sum() / max(S_['C1'][msk].sum(), 1e-300)) if msk.any() else np.nan
        d[f'{nm}_窗口Δ<0比例'] = float((D[msk] < -1e-6 * np.abs(S_['C1'][msk])).mean()) if msk.any() else np.nan
        d[f'{nm}_窗口Δ>0比例'] = float((D[msk] > 1e-6 * np.abs(S_['C1'][msk])).mean()) if msk.any() else np.nan
    # 正常高分尾部：C1 正常窗口最高 1% 上，C2 的正常分位（越低 = 尾部被压低）；异常排序保留：C1 与 C2 在异常窗口上的 Spearman
    from scipy.stats import spearmanr
    nm_ = wl == 0; c1n, c2n = S_['C1'][nm_], S_['C2'][nm_]
    top = c1n >= np.quantile(c1n, 0.99)
    d['正常尾部_C1前1%在C2中的平均分位'] = float((np.searchsorted(np.sort(c2n), c2n[top], 'right') / len(c2n)).mean())
    d['异常窗口_C1与C2_Spearman'] = float(spearmanr(S_['C1'][wl == 1], S_['C2'][wl == 1]).correlation) if wl.sum() > 2 else np.nan
    d['全部窗口_C1与C2_Spearman'] = float(spearmanr(S_['C1'], S_['C2']).correlation)
    d.update({f'核验_{k}': v for k, v in info['checks'].items()})
    d.update({k: info.get(k) for k in ('notta_vs_results_maxrel', 'C1_vs_frozen_maxrel', 'C1_vs_frozen_median_rel', 'sec', 'strict_timesnet')})
    return rows, d


if __name__ == '__main__':
    RUNS = os.environ.get('RUNS', f'{RUNS_DIR}'); OUTD = HERE if RUNS == f'{RUNS_DIR}' else os.environ.get('OUTD', '/tmp')
    P = sorted(os.path.join(r, f) for r, _, fs in os.walk(RUNS) for f in fs if f.endswith('.npz'))
    cwd = os.getcwd(); import summarize
    summarize.sliding_cache(sorted({(p.split('/')[-4], p.split('/')[-1][:-4]) for p in P})); os.chdir(cwd)
    with Pool(min(32, len(P))) as pool:
        O = pool.map(job, P)
    M = pd.DataFrame(sum([o[0] for o in O], [])); G = pd.DataFrame([o[1] for o in O])
    M.to_csv(f'{OUTD}/阶段一_逐运行.csv', index=False); G.to_csv(f'{OUTD}/阶段一_机制诊断.csv', index=False)
    M['组'] = np.where(M['集'].isin(PUB), '代表任务', '压力测试'); G['组'] = np.where(G['集'].isin(PUB), '代表任务', '压力测试')
    print('运行数', M.groupby('组')['实体'].size().to_dict(), '（每运行 6 个分支）')

    print('\n#### 0. 数学与实现核验（全部运行的最大值；相对误差）')
    ck = [c for c in G.columns if c.startswith('核验_')]
    print(G[ck + ['Rlev+Rcen−R_相对最大', 'notta_vs_results_maxrel', 'C1_vs_frozen_maxrel']].max().to_string())
    print('P7 状态被改变的批数合计：', int(G['核验_P7_changed'].sum()), '/', int(G['核验_P7_batches'].sum()), '；TimesNet 全部严格推理：',
          bool(G[G['骨干'] == 'TIMESNET']['strict_timesnet'].all()))

    MET = ['win_AUPRC', 'pt_VUS_PR', 'pt_AUROC', 'F1', 'R_FPR1', '起始响应', '末段响应', '起始检出', '末段检出', '测试正常误报_α1']
    for grp in ('代表任务', '压力测试'):
        X = M[M['组'] == grp]
        print(f'\n#### 1. {grp}：宏平均（{X["实体"].nunique()} 个实体 × 骨干，种子 0）')
        u = X.groupby('分支')[MET].mean().reindex(BR).rename(index=NAME); print(u.round(4).to_string())
        c1 = X[X['分支'] == 'C1'].set_index(['集', '实体', '骨干'])
        for b in ('C2', 'D0', 'D1', 'C0'):
            xb = X[X['分支'] == b].set_index(['集', '实体', '骨干'])
            dd = (xb[MET[:5]] - c1[MET[:5]])
            print(f'   {NAME[b]} − C1：宏平均 {dd.mean().round(4).to_dict()}；AUPRC 胜/负 {int((dd.win_AUPRC > 1e-4).sum())}/{int((dd.win_AUPRC < -1e-4).sum())}，'
                  f'VUS-PR 胜/负 {int((dd.pt_VUS_PR > 1e-4).sum())}/{int((dd.pt_VUS_PR < -1e-4).sum())}')
        for key in ('骨干', '集'):
            print(f'-- 按{key}（C2 − C1 与 D1 − C1，宏平均）')
            pv = X.pivot_table(index=key, columns='分支', values=['win_AUPRC', 'pt_VUS_PR', 'pt_AUROC', 'F1'], aggfunc='mean')
            out = pd.DataFrame({f'{m}_{b}−C1': pv[m][b] - pv[m]['C1'] for m in ('win_AUPRC', 'pt_VUS_PR', 'pt_AUROC', 'F1') for b in ('C2', 'D1')})
            out.insert(0, 'C1_AUPRC', pv['win_AUPRC']['C1']); print(out.round(4).to_string())
        print('-- 逐任务（窗口 AUPRC / 点 VUS-PR）')
        pv = X.pivot_table(index=['集', '实体', '骨干'], columns='分支', values=['win_AUPRC', 'pt_VUS_PR'])
        print(pd.concat({m: pv[m][BR] for m in ('win_AUPRC', 'pt_VUS_PR')}, axis=1).round(4).to_string())

    print('\n#### 2. 机制诊断（单元 = 窗口 × 通道；比例为占全部单元）')
    cols = ['水平残差占比', 'K1b拒绝', 'E>0', '重构水平在带外', '投影生效', '投影生效且E=0', 'S_CP>R+E', 'S_CP<R+E', '生效单元平均修正量', '修正移向观测水平比例',
            '投影减少的水平残差', '投影增加的水平残差', 'E均值', 'Δ均值', 'Δ相对C1', '窗口Δ<0比例', '窗口Δ>0比例']
    for grp in ('代表任务', '压力测试'):
        X = G[G['组'] == grp].set_index(['集', '实体', '骨干'])
        for nm in ('正常', '异常'):
            print(f'-- {grp}·{nm}窗口'); print(X[[f'{nm}_{c}' for c in cols]].rename(columns=lambda c: c.split('_', 1)[1]).round(4).to_string())
        print(f'-- {grp}·按骨干平均（正常 / 异常 的水平残差占比、投影生效比例）')
        print(X.groupby(level='骨干')[['正常_水平残差占比', '异常_水平残差占比', '正常_水平残差占比_窗口中位', '异常_水平残差占比_窗口中位',
                                     '正常_投影生效', '异常_投影生效', '正常_投影生效且E=0', '异常_投影生效且E=0', '正常_Δ相对C1', '异常_Δ相对C1']].mean().round(4).to_string())
        print(f'-- {grp}·排序保留与正常尾部')
        print(X[['正常尾部_C1前1%在C2中的平均分位', '异常窗口_C1与C2_Spearman', '全部窗口_C1与C2_Spearman']].round(4).to_string())

    X = M[M['组'] == '代表任务']; mm = X.groupby('分支')[['win_AUPRC', 'pt_VUS_PR']].mean()
    print('\n#### 3. 采纳筛选（代表任务 20 个；事先标准）')
    print(f'   1. AUPRC 宏平均 C2 − C1 = {mm.loc["C2", "win_AUPRC"] - mm.loc["C1", "win_AUPRC"]:+.4f}；VUS-PR 宏平均 C2 − C1 = {mm.loc["C2", "pt_VUS_PR"] - mm.loc["C1", "pt_VUS_PR"]:+.4f}（容差 −0.005）')
    g = G[G['组'] == '代表任务']
    print(f'   3. 投影生效单元比例：正常 {g["正常_投影生效"].mean():.4f}，异常 {g["异常_投影生效"].mean():.4f}；K1b 拒绝比例：正常 {g["正常_K1b拒绝"].mean():.4f}，异常 {g["异常_K1b拒绝"].mean():.4f}；'
          f'S_CP ≠ R+E 的单元：正常 {(g["正常_S_CP>R+E"] + g["正常_S_CP<R+E"]).mean():.4f}，异常 {(g["异常_S_CP>R+E"] + g["异常_S_CP<R+E"]).mean():.4f}')
