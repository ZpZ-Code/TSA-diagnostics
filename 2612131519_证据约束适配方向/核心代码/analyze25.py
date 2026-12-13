"""Step 25 分析：python analyze25.py > <报告目录>/结果.txt（另写 <报告目录>/逐运行指标.csv、逐批诊断.csv）
性能（第 8 节）：A0 = 冻结 B5_20 的已有结果（Step 24 同一冻结轨道的 C1 = S、C0 = R，种子 0）；另报本轮 A0 重跑与已有结果的一致性。
  每个分支对 S = R + E 与 R-only 各算：窗口 AUPRC（梯形）、AP、点 VUS-PR、点 AUROC、点 F1（三 α 平均）、窗口 Recall@FPR1%、测试正常窗口误报率（α=1）。
  阈值取验证分数 (100−α) 分位；验证流不学习保序流，三个分支的验证分数相同。
诊断（第 7 节）：逐批记录（*_batches.json）+ 逐窗口集合与学习前后残差；测试标签只用于第 7.4 节离线诊断。"""
import json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
T = '/data/datasets/zpz/warehouse/TSA'; RES = f'{T}/results'; OUT = f'{RES}/A1/B5_21_evdir'; S24 = f'{RES}/A1/Step24_cproj/runs'
REP = sys.argv[1] if len(sys.argv) > 1 else '.'
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
ALPHAS = (0.5, 1.0, 5.0); WIN = 10; B = 256
TASKS = [('GECCO', 'GECCO'), ('PSM', 'PSM'), ('PUMP', 'PUMP'), ('SWaT', 'SWaT'), ('SMD', 'machine-1-1')]
BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400)


def metrics(s, sv, wl, pl, sw):
    from sklearn.metrics import precision_recall_curve, auc, roc_curve, average_precision_score
    import strict_eval as SE
    from metrics import prf
    thr = {al: np.percentile(sv, 100 - al) for al in ALPHAS}
    p, r, _ = precision_recall_curve(wl, s); fpr, tpr, _ = roc_curve(wl, s); pm = SE.pt_metrics(s, pl, sw, {})
    return dict(AUPRC=float(auc(r, p)), AP=float(average_precision_score(wl, s)), VUS_PR=pm['VUS_PR'], AUROC=pm['AUC_ROC'],
                F1=float(np.mean([prf(s > thr[al], pl)[2] for al in ALPHAS])), R_FPR1=float(np.interp(0.01, fpr, tpr)),
                正常误报=float((s[wl == 0] > thr[1.0]).mean()))


def perf_job(a):
    ds, ent, bb = a
    nd = f'{RES}/{"strict_tn/" if bb == "TIMESNET" else ""}NoTTA/{ds}/{bb}/seed0/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    z = np.load(f'{S24}/{ds}/{bb}/seed0/{ent}.npz')
    src = {'A0': (z['test_C1'], z['val_C1'], z['test_C0'], z['val_C0'])}
    for m in ('A0重跑', 'A1', 'A2'):
        f = f'{OUT}/{m[:2]}/{ds}/{bb}/seed0/{ent}.npz'
        if os.path.isfile(f):
            y = np.load(f); src[m] = (y['test_S'], y['val_S'], y['test_R'], y['val_R'])
    rows = []
    for m, (s, sv, r, rv) in src.items():
        for sc, (a_, b_) in (('S=R+E', (s, sv)), ('R-only', (r, rv))):
            rows.append(dict(集=ds, 实体=ent, 骨干=bb, 分支=m, 分数=sc, **metrics(a_.astype(np.float64), b_.astype(np.float64), wl, pl, sw)))
    if 'A0重跑' in src:
        x, y = src['A0'][0].astype(np.float64), src['A0重跑'][0].astype(np.float64)
        rows[-1]['_A0一致_中位相对差'] = float(np.median(np.abs(x - y) / np.maximum(np.abs(x), 1e-12)))
    return rows


def diag_job(a):
    """逐批诊断 + 7.4 标签离线诊断"""
    ds, ent, bb = a; out = []
    rs = {}
    for m in ('A0', 'A1', 'A2'):
        f = f'{OUT}/{m}/{ds}/{bb}/seed0/{ent}'
        if not os.path.isfile(f + '.npz'):
            continue
        z = np.load(f + '.npz'); BL = json.load(open(f + '_batches.json')); wl = z['test_labels'].astype(int)
        rs[m] = z['test_R'].astype(np.float64)
        for r in BL:
            b = r['b']; sl = slice(b * B, min((b + 1) * B, len(wl)))
            y = wl[sl]; Nm, Pm = z['w_N'][sl].astype(bool), z['w_P'][sl].astype(bool)
            d = dict(集=ds, 骨干=bb, 分支=m, **{k: v for k, v in r.items()}, 批异常比例=float(y.mean()),
                     N中真实异常=int((y[Nm] == 1).sum()), P中真实异常=int((y[Pm] == 1).sum()), P中真实正常=int((y[Pm] == 0).sum()))
            Rb, Ra = z['w_Rb'][sl].astype(np.float64), z['w_Ra'][sl].astype(np.float64)
            if (y == 1).any() and (y == 0).any() and np.isfinite(Rb).all():
                d['真实间隔_前'] = float(Rb[y == 1].mean() - Rb[y == 0].mean()); d['真实间隔_后'] = float(Ra[y == 1].mean() - Ra[y == 0].mean())
                d['真实间隔_尺度'] = float(Rb[y == 1].mean() + Rb[y == 0].mean())
            out.append(d)
    # 7.4 后续批次：A2（或 A1）在批 b 改变了更新（投影生效或拒绝 / 缩步）后，批 b+1 上相对 A0 的真实分离变化
    #   δ = mean_{异常窗口} log(R_X / R_A0) − mean_{正常窗口} log(R_X / R_A0)（只取批 b+1 同时含正常与异常窗口）
    nxt = []
    if 'A0' in rs:
        z = np.load(f'{OUT}/A0/{ds}/{bb}/seed0/{ent}.npz'); wl = z['test_labels'].astype(int)
        for m in ('A1', 'A2'):
            if m not in rs:
                continue
            BL = json.load(open(f'{OUT}/{m}/{ds}/{bb}/seed0/{ent}_batches.json'))
            for r in BL:
                if not r['case'].endswith('_np'):
                    continue
                changed = (r.get('proj_on', False) or r['eta'] != 1.0)
                b1 = r['b'] + 1; sl = slice(b1 * B, min((b1 + 1) * B, len(wl))); y = wl[sl]
                if sl.start >= len(wl) or not ((y == 1).any() and (y == 0).any()):
                    continue
                lr = np.log(np.maximum(rs[m][sl], 1e-300) / np.maximum(rs['A0'][sl], 1e-300))
                nxt.append(dict(集=ds, 骨干=bb, 分支=m, 本批改变更新=changed, 下一批分离变化=float(lr[y == 1].mean() - lr[y == 0].mean())))
    return out, nxt


if __name__ == '__main__':
    jobs = [(d, e, bb) for d, e in TASKS for bb in BBS]
    cwd = os.getcwd(); import summarize; summarize.sliding_cache(sorted({(d, e) for d, e, _ in jobs})); os.chdir(cwd)
    with Pool(20) as p:
        P = pd.DataFrame(sum(p.map(perf_job, jobs), [])); Dg = p.map(diag_job, jobs)
    D = pd.DataFrame(sum([x[0] for x in Dg], [])); NX = pd.DataFrame(sum([x[1] for x in Dg], []))
    P.to_csv(f'{REP}/逐运行指标.csv', index=False); D.to_csv(f'{REP}/逐批诊断.csv', index=False)
    print('运行数', P.groupby(['分支', '分数']).size().unstack().to_dict())
    if '_A0一致_中位相对差' in P:
        print('本轮 A0 重跑与冻结 B5_20 已有结果：窗口分数中位相对差 最大', float(P['_A0一致_中位相对差'].max()))
    MET = ['AUPRC', 'AP', 'VUS_PR', 'AUROC', 'F1', 'R_FPR1', '正常误报']

    print('\n#### 8. 性能（20 个代表任务，种子 0）')
    for sc in ('S=R+E', 'R-only'):
        X = P[(P['分数'] == sc) & P['分支'].isin(['A0', 'A1', 'A2'])]
        print(f'-- {sc}：宏平均'); print(X.groupby('分支')[MET].mean().round(4).to_string())
        pv = X.pivot_table(index=['集', '骨干'], columns='分支', values=MET)
        for a_, b_ in (('A1', 'A0'), ('A2', 'A0'), ('A2', 'A1')):
            dd = pd.DataFrame({m: pv[m][a_] - pv[m][b_] for m in MET})
            print(f'   {a_} − {b_}：宏平均 {dd.mean().round(4).to_dict()}；AUPRC 胜/负 {int((dd.AUPRC > 1e-4).sum())}/{int((dd.AUPRC < -1e-4).sum())}，'
                  f'VUS-PR 胜/负 {int((dd.VUS_PR > 1e-4).sum())}/{int((dd.VUS_PR < -1e-4).sum())}')
        print(f'-- {sc}：逐任务配对差（AUPRC / AP / VUS-PR / AUROC / F1）')
        out = pd.concat({f'{a_}−{b_}': pd.DataFrame({m: pv[m][a_] - pv[m][b_] for m in ['AUPRC', 'AP', 'VUS_PR', 'AUROC', 'F1']}) for a_, b_ in (('A1', 'A0'), ('A2', 'A0'), ('A2', 'A1'))}, axis=1)
        out.insert(0, ('A0', 'AUPRC'), pv['AUPRC']['A0']); print(out.round(4).to_string())
        for key in ('集', '骨干'):
            g = X.groupby([key, '分支'])[['AUPRC', 'VUS_PR', 'AUROC', 'F1']].mean().unstack('分支')
            print(f'-- {sc}：按{key}'); print(pd.DataFrame({f'{m}_{a_}−A0': g[m][a_] - g[m]['A0'] for m in ['AUPRC', 'VUS_PR', 'AUROC', 'F1'] for a_ in ('A1', 'A2')}).round(4).to_string())

    np_ = D[D['case'].astype(str).str.endswith('_np')].copy()
    np_['G降_d0'] = np_['G_d0'] < np_['G0'] - 1e-6 * np_['scaleG']; np_['L降_d0'] = np_['L_d0'] < np_['L0']
    np_['冲突_cos>0'] = np_['cos_gh'] > 0
    np_['一阶违反'] = (np_['gd0'] > 0) | (np_['hd0'] < 0)
    print('\n#### 7.1 原始 Adam 候选 d0（A0 轨道，N、P 同时非空的批次）')
    A0 = np_[np_['分支'] == 'A0']
    f = lambda X: pd.Series(dict(批数=len(X), L降=X['L降_d0'].mean(), G降=X['G降_d0'].mean(), L降且G降=(X['L降_d0'] & X['G降_d0']).mean(),
                                 一阶违反=X['一阶违反'].mean(), gd0大于0=(X['gd0'] > 0).mean(), hd0小于0=(X['hd0'] < 0).mean(),
                                 cos_gh中位=X['cos_gh'].median(), 冲突比例=X['冲突_cos>0'].mean(), G相对变化中位=((X['G_d0'] - X['G0']) / X['scaleG']).median()))
    print(pd.concat({'全部': f(A0)}, axis=1).T.round(4).to_string())
    print(A0.groupby(['集', '骨干']).apply(f).round(4).to_string())
    print('   （冲突：cos(g, h) > 0 时，沿 −g 降低 L 的方向一阶上会减小 G）')

    print('\n#### 7.2 学习行为（每个分支；比例的分母见列名）')
    def g2(X):
        n = len(X); npb = X[X['case'].astype(str).str.endswith('_np')]; learn = X[X['case'] != 'no_learn']
        r = dict(总批数=n, 学习批=len(learn), NP非空批占学习批=len(npb) / max(len(learn), 1))
        if len(npb):
            r.update(原方向违反=((npb['gd0'] > 0) | (npb['hd0'] < 0)).mean(), 投影生效=npb['proj_on'].fillna(False).astype(bool).mean() if 'proj_on' in npb else np.nan,
                     cos_d0_dstar中位=npb['cos_d0_ds'].median() if 'cos_d0_ds' in npb else np.nan, 相对位移中位=npb['rel_shift'].median() if 'rel_shift' in npb else np.nan,
                     接受=(npb['eta'] > 0).mean(), 全步接受=(npb['eta'] == 1).mean(), 缩步接受=npb['eta'].isin([0.5, 0.25]).mean(), 拒绝=(npb['eta'] == 0).mean(),
                     退化为零=(npb['eta'] == -1).mean(), 平均有效步长=(npb['eta'].clip(lower=0)).mean(),
                     ΔL均值_相对=((npb['L_new'] - npb['L0']) / npb['L0'].abs()).mean(), ΔG均值_相对=((npb['G_new'] - npb['G0']) / npb['scaleG']).mean(),
                     G被侵蚀的批=((npb['G_new'] < npb['G0'] - 1e-6 * npb['scaleG'])).mean())
        r['参数累计移动'] = X['move'].fillna(0).sum()
        r['NP批学习耗时_ms'] = 1000 * npb['t'].mean() if len(npb) else np.nan
        r['原learn耗时_ms'] = 1000 * X['t_orig'].mean() if 't_orig' in X and X['t_orig'].notna().any() else np.nan
        return pd.Series(r)
    print(D.groupby('分支').apply(g2).round(4).to_string())
    print('-- 按集 × 骨干 × 分支')
    print(D.groupby(['集', '骨干', '分支']).apply(g2)[['NP非空批占学习批', '原方向违反', '投影生效', '接受', '拒绝', '缩步接受', '参数累计移动', 'ΔL均值_相对', 'ΔG均值_相对', 'G被侵蚀的批']].round(4).to_string())
    acc = np_[(np_['分支'] != 'A0') & (np_['eta'] > 0)]
    viol = int(((acc['L_new'] > acc['L0'] + 1e-6 * acc['L0'].abs()) | (acc['G_new'] < acc['G0'] - 1e-6 * acc['scaleG'])).sum())
    print(f'有限步长约束：A1、A2 接受的 {len(acc)} 个批次中违反 {viol} 个')
    if 'active' in np_:
        print('A2 主动集分布：', np_[np_['分支'] == 'A2']['active'].value_counts().to_dict())

    print('\n#### 7.4 代理证据（测试标签只作离线诊断）')
    x = np_.copy()
    print('-- N、P 中的真实异常比例（N、P 同时非空的批次合计）')
    print(x.groupby('分支').apply(lambda X: pd.Series(dict(N中异常比例=X['N中真实异常'].sum() / max(X['nN'].sum(), 1), P中异常比例=X['P中真实异常'].sum() / max(X['nP'].sum(), 1),
                                                           批异常比例均值=X['批异常比例'].mean()))).round(4).to_string())
    print(x[x['分支'] == 'A0'].groupby('集').apply(lambda X: pd.Series(dict(N中异常比例=X['N中真实异常'].sum() / max(X['nN'].sum(), 1),
                                                                       P中异常比例=X['P中真实异常'].sum() / max(X['nP'].sum(), 1)))).round(4).to_string())
    y = x[x['真实间隔_前'].notna()].copy()
    y['代理ΔG'] = (y['G_new'] - y['G0']) / y['scaleG']; y['真实Δ'] = (y['真实间隔_后'] - y['真实间隔_前']) / y['真实间隔_尺度']
    from scipy.stats import spearmanr
    print('-- 代理间隔变化 与 真实（标签）间隔变化：同号比例、Spearman（批内同时有正常与异常窗口的 N/P 批）')
    for m, Y in y.groupby('分支'):
        Y = Y[(Y['代理ΔG'].abs() > 0) | (Y['真实Δ'].abs() > 0)]
        if len(Y) > 2:
            print(f'   {m}: 批数 {len(Y)}，同号 {float((np.sign(Y["代理ΔG"]) == np.sign(Y["真实Δ"])).mean()):.3f}，Spearman {spearmanr(Y["代理ΔG"], Y["真实Δ"]).correlation:.3f}，'
                  f'真实间隔被侵蚀的批 {float((Y["真实Δ"] < 0).mean()):.3f}')
    a2 = x[(x['分支'] == 'A2') & (x['proj_on'] == True)]
    print(f'-- A2 投影生效的 {len(a2)} 个批次：P 中真实正常比例 {a2["P中真实正常"].sum() / max(a2["nP"].sum(), 1):.4f}；'
          f'批内没有任何真实异常的比例 {float((a2["批异常比例"] == 0).mean()):.3f}（此时投影保护的 P 全是正常漂移）')
    if len(NX):
        print('-- 后续批次：批 b 的更新被改变后，批 b+1 上相对 A0 的真实分离变化 δ（> 0 有利）')
        print(NX.groupby(['分支', '本批改变更新'])['下一批分离变化'].agg(['count', 'mean', 'median', lambda v: (v > 0).mean()]).round(4).to_string())
