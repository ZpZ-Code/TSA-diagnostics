"""Step 27 分析：python analyze27.py <报告目录> > <报告目录>/结果.txt（另写 逐运行指标.csv、轨迹分化.csv）
性能：原方法 = 冻结 B5_20 的已有结果（Step 24 同一冻结轨道 C1，种子 0）；OR = 本轮运行。验证流程不变，两者阈值来源相同（验证分数）。
诊断：ORIG（冻结原方法 + 只读记录）与 OR 两条在线轨迹逐批对齐比较；测试标签只用于第 5 节离线分段诊断。"""
import json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
T = '/data/datasets/zpz/warehouse/TSA'; RES = f'{T}/results'; OUT = f'{RES}/A1/B5_22_orgate'; S24 = f'{RES}/A1/Step24_cproj/runs'
REP = sys.argv[1] if len(sys.argv) > 1 else '.'
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
ALPHAS = (0.5, 1.0, 5.0); WIN = 10; B = 256
TASKS = [('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)


def segs(y):
    d = np.diff(np.r_[0, y.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def job(a):
    from sklearn.metrics import precision_recall_curve, auc, roc_curve, average_precision_score
    import strict_eval as SE
    from metrics import prf
    ds, ent, bb = a; base = dict(集=ds, 骨干=bb)
    nd = f'{RES}/{"strict_tn/" if bb == "TIMESNET" else ""}NoTTA/{ds}/{bb}/seed0/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    z24 = np.load(f'{S24}/{ds}/{bb}/seed0/{ent}.npz')
    O = np.load(f'{OUT}/ORIG/{ds}/{bb}/seed0/{ent}.npz'); X = np.load(f'{OUT}/OR/{ds}/{bb}/seed0/{ent}.npz')
    jO = json.load(open(f'{OUT}/ORIG/{ds}/{bb}/seed0/{ent}.json')); jX = json.load(open(f'{OUT}/OR/{ds}/{bb}/seed0/{ent}.json'))
    sv = z24['val_C1'].astype(np.float64)
    perf = []
    for nm, s in (('原方法', z24['test_C1'].astype(np.float64)), ('OR', X['test_S'].astype(np.float64))):
        thr = {al: np.percentile(sv, 100 - al) for al in ALPHAS}
        p, r, _ = precision_recall_curve(wl, s); fpr, tpr, _ = roc_curve(wl, s); pm = SE.pt_metrics(s, pl, sw, {})
        perf.append(dict(base, 分支=nm, AUPRC=float(auc(r, p)), AP=float(average_precision_score(wl, s)), VUS_PR=pm['VUS_PR'], AUROC=pm['AUC_ROC'],
                         F1=float(np.mean([prf(s > thr[al], pl)[2] for al in ALPHAS])), R_FPR1=float(np.interp(0.01, fpr, tpr)), 正常误报=float((s[wl == 0] > thr[1.0]).mean())))
    # ---- 触发与核验 ----
    C = O['a'].shape[1]; nb = O['a'].shape[0]
    d = dict(base, 通道=C, 批数=nb, 验证分数一致=float(np.abs(X['val_S'] - sv.astype(np.float32)).max()),
             ORIG与冻结_中位相对差=jO.get('S_vs_frozen_median_rel'),
             触发比例_ORIG轨道=float(O['trig'].mean()), 触发比例_OR轨道=float(X['trig'].mean()), 有触发的批_OR=float(X['trig'].any(1).mean()),
             **{f'核验_{k}_{m}': j['checks'][k] for m, j in (('ORIG', jO), ('OR', jX)) for k in ('eff_interval_maxdiff', 'internal_store_diff_channels', 'center_bound_violations', 'center_move_over_halfwidth_max')})
    # ---- 轨迹分化（逐批对齐）----
    sd = O['sd']; dm = np.abs(X['m'] - O['m']) / np.maximum(sd, 1e-12)
    first = np.where((np.abs(X['m'] - O['m']) > 0).any(1))[0]
    trig_first = np.where(X['trig'].any(1))[0]
    d.update(首个水平中心分化批=int(first[0]) if len(first) else -1, 首个触发批_OR=int(trig_first[0]) if len(trig_first) else -1,
             水平中心不同的通道批比例=float((dm > 0).mean()), 水平中心差_中位_sd=float(np.median(dm[dm > 0])) if (dm > 0).any() else 0.0,
             水平中心差_最大_sd=float(dm.max()), 水平中心差超过1sd的比例=float((dm > 1).mean()),
             offset不同的通道批比例=float((np.abs(X['offset'] - O['offset']) > 0).mean()),
             offset差_最大_sd=float((np.abs(X['offset'] - O['offset']) / np.maximum(sd, 1e-12)).max()),
             有效区间不同的通道批比例=float(((np.abs(X['vlo'] - O['vlo']) > 0) | (np.abs(X['vhi'] - O['vhi']) > 0)).mean()),
             a判决不同=float((X['a'] != O['a']).mean()), κ判决不同=float((X['kap'] != O['kap']).mean()),
             流参数范数相对差_末批=float(abs(X['flow'][-1] - O['flow'][-1]) / max(abs(O['flow'][-1]), 1e-12)))
    for k in ('S', 'R', 'E'):
        a_, b_ = X[f'test_{k}'].astype(np.float64), O[f'test_{k}'].astype(np.float64)
        diff = np.abs(a_ - b_); rel = diff / np.maximum(np.abs(b_), 1e-12)
        d[f'{k}_不同的窗口比例'] = float((rel > 1e-4).mean()); d[f'{k}_相对差中位(不同窗口)'] = float(np.median(rel[rel > 1e-4])) if (rel > 1e-4).any() else 0.0
    d['E_仅一方为零的窗口比例'] = float(((X['test_E'] > 0) != (O['test_E'] > 0)).mean())
    # ---- 第 5 节：分段离线诊断（窗口标签；log(S_OR / S_原) 与 α=1 判定）----
    so, sx = O['test_S'].astype(np.float64), X['test_S'].astype(np.float64); thr1 = np.percentile(sv, 99)
    lr = np.log(np.maximum(sx, 1e-300) / np.maximum(so, 1e-300))
    ph = np.full(len(wl), '正常', object)
    for a0, a1 in segs(wl):
        ph[a0:min(a0 + 10, a1)] = '异常起始'; ph[min(a0 + 10, a1):a1] = '持续异常'
        rec_end = min(a1 + B, len(wl)); m_ = ph[a1:rec_end] == '正常'; ph[a1:rec_end][m_] = '恢复'
    seg = []
    for p_ in ('正常', '异常起始', '持续异常', '恢复'):
        mk = ph == p_
        if mk.any():
            seg.append(dict(base, 阶段=p_, 窗口数=int(mk.sum()), 对数分数比均值=float(lr[mk].mean()), 分数变化的窗口=float((np.abs(lr[mk]) > 1e-4).mean()),
                            判异_原=float((so[mk] > thr1).mean()), 判异_OR=float((sx[mk] > thr1).mean())))
    # 触发发生在哪类批：批内是否含真实异常窗口
    bl = np.array([wl[i * B:(i + 1) * B].any() for i in range(nb)])
    d['触发_含异常批的比例'] = float(X['trig'][bl].sum() / max(X['trig'].sum(), 1)); d['含异常批占比'] = float(bl.mean())
    return perf, d, seg


if __name__ == '__main__':
    jobs = [(d, e, bb) for d, e in TASKS for bb in BBS]
    cwd = os.getcwd(); import summarize; summarize.sliding_cache(sorted({(d, e) for d, e, _ in jobs})); os.chdir(cwd)
    with Pool(20) as p:
        O = p.map(job, jobs)
    P = pd.DataFrame(sum([o[0] for o in O], [])); D = pd.DataFrame([o[1] for o in O]); G = pd.DataFrame(sum([o[2] for o in O], []))
    P.to_csv(f'{REP}/逐运行指标.csv', index=False); D.to_csv(f'{REP}/轨迹分化.csv', index=False)
    MET = ['AUPRC', 'AP', 'VUS_PR', 'AUROC', 'F1', 'R_FPR1', '正常误报']
    print('#### 0. 核验')
    print('验证分数与原方法一致（最大差）', D['验证分数一致'].max(), '；ORIG 重跑与冻结结果中位相对差最大', D['ORIG与冻结_中位相对差'].max())
    ck = [c for c in D.columns if c.startswith('核验_')]
    print(D[ck].agg(['max', 'sum']).T.to_string())
    print('\n#### 1. 性能（20 个代表任务，种子 0）：宏平均与配对差（OR − 原方法）')
    print(P.groupby('分支')[MET].mean().round(4).to_string())
    pv = P.pivot_table(index=['集', '骨干'], columns='分支', values=MET); dd = pd.DataFrame({m: pv[m]['OR'] - pv[m]['原方法'] for m in MET})
    print('宏平均差', dd.mean().round(4).to_dict())
    print(f'AUPRC 胜/负/平 {int((dd.AUPRC > 1e-4).sum())}/{int((dd.AUPRC < -1e-4).sum())}/{int((dd.AUPRC.abs() <= 1e-4).sum())}；'
          f'VUS-PR {int((dd.VUS_PR > 1e-4).sum())}/{int((dd.VUS_PR < -1e-4).sum())}/{int((dd.VUS_PR.abs() <= 1e-4).sum())}；'
          f'F1 {int((dd.F1 > 1e-4).sum())}/{int((dd.F1 < -1e-4).sum())}/{int((dd.F1.abs() <= 1e-4).sum())}')
    out = dd.copy(); out.insert(0, '原方法_AUPRC', pv['AUPRC']['原方法']); print(out.round(4).to_string())
    for key in ('集', '骨干'):
        print(f'-- 按{key}'); print(dd.groupby(level=key).mean()[['AUPRC', 'AP', 'VUS_PR', 'AUROC', 'F1', '正常误报']].round(4).to_string())
    print('\n#### 2. a = 0、κ = 1 的触发比例（通道 × 批）')
    print(D.set_index(['集', '骨干'])[['通道', '批数', '触发比例_ORIG轨道', '触发比例_OR轨道', '有触发的批_OR', '触发_含异常批的比例', '含异常批占比']].round(4).to_string())
    print('全部平均：ORIG 轨道', round(D['触发比例_ORIG轨道'].mean(), 4), '，OR 轨道', round(D['触发比例_OR轨道'].mean(), 4))
    print('\n#### 3. 轨迹分化（OR vs ORIG，逐批对齐）')
    cols = ['首个触发批_OR', '首个水平中心分化批', '水平中心不同的通道批比例', '水平中心差_中位_sd', '水平中心差_最大_sd', '水平中心差超过1sd的比例', 'offset不同的通道批比例',
            'offset差_最大_sd', '有效区间不同的通道批比例', 'a判决不同', 'κ判决不同', '流参数范数相对差_末批',
            'S_不同的窗口比例', 'S_相对差中位(不同窗口)', 'R_不同的窗口比例', 'R_相对差中位(不同窗口)', 'E_不同的窗口比例', 'E_相对差中位(不同窗口)', 'E_仅一方为零的窗口比例']
    print(D.set_index(['集', '骨干'])[cols].round(4).to_string())
    print('-- 平均'); print(D[cols].mean().round(4).to_string())
    print('\n#### 4. 分段离线诊断（测试标签只作诊断；log(S_OR/S_原) 均值、分数变化的窗口比例、α=1 判异率）')
    print(G.groupby('阶段')[['窗口数', '对数分数比均值', '分数变化的窗口', '判异_原', '判异_OR']].mean().round(4).to_string())
    print(G.set_index(['集', '骨干', '阶段'])[['对数分数比均值', '分数变化的窗口', '判异_原', '判异_OR']].round(4).to_string())
