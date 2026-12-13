"""最终实现验收（二）：B5_20_k1b 正式在线运行（fz_main 444 + fz_ext 891）与离线 K1b（Step 19 同一脚本 timemem19.Auth，读 B5_19_evid 导出）逐运行比对，
并用在线分数重新计格。python verify_fz.py > 验收.txt
一致性（每次运行）：
  授权    在线 ã（check/auth.npz）vs 离线 K1b：验证流、测试流逐窗口逐通道不一致的单元数
  阈值    在线 result.json 阈值（α=1）vs 离线 percentile(离线验证分数)；现场集为逐通道阈值
  分数    在线测试窗口分数 vs 离线 K1b 分数：最大绝对差 / 离线分数最大绝对值
  轨道    在线 check.json：R、dl²、逐批动态振幅区间相对 B5_19_evid 导出（B5_14 轨道）的最大差
计格（三种子平均；每格对四基线最好者；基线为 Step 16 严格轨道 / MSL·SMAP 本轮逐运行表）：
  四项 × 3α 原口径（主表 240、MSL+SMAP 96、现场 240），以及不重复计数口径：
  排序指标（AUROC、AUPRC、VUS-PR）不依赖 α，每个（集, 骨干, 指标）只计 1 格，与四基线在三个 α 下的全部 9 个配置中最好者比较（保守）；
  F1@α 依赖 α，仍每个 α 计 1 格。每个（集, 骨干）6 格：主表 120、MSL+SMAP 48、现场 120。"""
import json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{T}/诊断/2612112244_MSL补充'); import msl_ext  # noqa: F401,E402  给 B5_14 core.data 补 MSL/SMAP（timemem19.source_amps 用）
sys.path.insert(0, f'{T}/诊断/2612111654_时间记忆'); import timemem19 as TM  # noqa: E402
import strict_eval as SE                                                       # noqa: E402
ON = f'{T}/results/A1/B5_20_k1b'; EV = TM.EV; RES = f'{T}/results'
ALPHAS = (0.5, 1.0, 5.0); WIN = 10; BBS = ['MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER']; BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']; EXT = ['MSL', 'SMAP']
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']; MF = ['macro_AUROC', 'macro_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)


def tasks():
    t = [tuple(x) for x in json.load(open(f'{HERE}/tasks_main444.json'))]
    for ds in EXT:
        for bb in BBS:
            for s in (0, 1, 2):
                d = f'{EV}/{ds}/{bb}/seed{s}'
                t += [(ds, e, bb, s, None) for e in sorted(os.listdir(d)) if e != ds and os.path.isfile(f'{d}/{e}/export.npz')]
    return t


def field_metrics(ds, seed, S, Vs):
    """现场集严格口径（与 strict_eval.field_job 同一计算）：S (N, C) 测试逐通道分数，Vs (Nv, C) 验证逐通道分数"""
    import summarize_perch as SP, summarize_perch_point as SPP
    from metrics import prf, sliding_window
    SP.PD = SPP.PD = f'{T}/data/07_FieldV3/perch33_s{seed}'; SPP._D.clear()
    y, ign, _ = SP.cell_labels(ds); te, X = SPP.dset(ds)
    ev = [c for c in range(te.shape[1]) if (te[:, c] == 1).any() and (te[:, c] == 0).any()]
    thr = {al: np.percentile(Vs, 100 - al, axis=0) for al in ALPHAS}
    w, _ = SP.evaluate(S, y, ign, thr[1.0]); vus, rows = [], []
    for c in ev:
        try:
            swc = max(1, sliding_window(X[:, c]))
        except Exception:
            swc = WIN
        lab = te[WIN - 1:, c]; k = lab != -1
        try:
            vus.append(SE.pt_metrics(S[k, c], (lab[k] == 1).astype(int), swc, {})['VUS_PR'])
        except Exception:
            vus.append(np.nan)
    for al in ALPHAS:
        f1 = []
        for c in ev:
            lab = te[WIN - 1:, c]; k = lab != -1; f1.append(prf(S[k, c] > thr[al][c], lab[k] == 1)[2])
        rows.append(dict(alpha=al, macro_AUROC=w['macro_AUROC'], macro_AUPRC=w['macro_AUPRC'], **{'pt_VUS-PR': float(np.nanmean(vus)), 'pt_F1@alpha': float(np.mean(f1))}))
    return rows


def job(t):
    from sklearn.metrics import precision_recall_curve, auc
    from metrics import prf
    ds, ent, bb, seed, perch = t
    field = perch is not None
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed)
    od = f'{ON}/{ds}/{bb}/seed{seed}/{ent}'; cd = f'{ON}/check/{ds}/{bb}/seed{seed}/{ent}'
    if not os.path.isfile(f'{cd}/check.json'):
        return dict(base, 缺失=1), []
    d = np.load(f'{EV}/{ds}/{bb}/seed{seed}/{ent}/export.npz')
    au = TM.Auth(d, TM.source_amps(ds, ent, bb, perch.split('=', 1)[1] if field else None))
    Av, _ = au.stream('val', au.vt_tail)
    At, _ = au.stream('test', np.asarray(d['val_amp'], np.float64)[-(TM.NROLL - 1):] if au.contig else None)
    Av, At = Av['K1b'], At['K1b']
    Sv = d['val_R'].astype(np.float64) + (1 - Av) * d['val_dl2'].astype(np.float64)
    St = d['test_R'].astype(np.float64) + (1 - At) * d['test_dl2'].astype(np.float64)
    A = np.load(f'{cd}/auth.npz'); ck = json.load(open(f'{cd}/check.json'))
    rj = json.load(open(f'{od}/alpha1.0/B5_20/result.json'))
    r = dict(base, 缺失=0, 秒=rj['seconds'], 批数=rj['n_batches'], 测试窗口=int(At.shape[0]), 通道=int(At.shape[1]), 授权不一致_验证=int((A['val_a'] != Av).sum()), 授权单元_验证=int(Av.size),
             授权不一致_测试=int((A['test_a'] != At).sum()), 授权单元_测试=int(At.size), 相对G2翻转_测试=float((d['test_a'] != At).mean()),
             **{f'轨道_{k}': v for k, v in ck.items() if k.endswith(('maxabs', 'maxrel'))}, strict=ck.get('strict_timesnet'))
    if field:
        son = np.load(f'{od}/alpha1.0/B5_20/test_scores_ch_w_tta.npy').astype(np.float64); von = np.load(f'{od}/alpha1.0/B5_20/val_scores_ch.npy').astype(np.float64)
        r['阈值相对差_α1'] = float(np.max(np.abs(np.percentile(von, 99, axis=0) - np.percentile(Sv, 99, axis=0)) / np.maximum(np.abs(np.percentile(Sv, 99, axis=0)), 1e-12)))
        r['分数最大差_相对尺度'] = float(np.abs(son - St).max() / max(np.abs(St).max(), 1e-12))
        r['验证分数最大差_相对尺度'] = float(np.abs(von - Sv).max() / max(np.abs(Sv).max(), 1e-12))
        M = [dict(base, 方法=nm, **x) for nm, S_, V_ in (('B5_20', son, von), ('K1b离线', St, Sv)) for x in field_metrics(ds, seed, S_, V_)]
        return r, M
    son = np.load(f'{od}/alpha1.0/B5_20/test_scores_w_tta.npy').astype(np.float64); s_off = St.mean(1)
    thr_on = {al: json.load(open(f'{od}/alpha{al}/B5_20/result.json'))['threshold'] for al in ALPHAS}
    thr_off = {al: float(np.percentile(Sv.mean(1), 100 - al)) for al in ALPHAS}
    r['阈值相对差_α1'] = abs(thr_on[1.0] - thr_off[1.0]) / max(abs(thr_off[1.0]), 1e-12)
    r['验证分数最大差_相对尺度'] = float(np.abs(A['val_S'].astype(np.float64) - Sv.mean(1)).max() / max(np.abs(Sv.mean(1)).max(), 1e-12))
    r['分数最大差_相对尺度'] = float(np.abs(son - s_off).max() / max(np.abs(s_off).max(), 1e-12))
    r['分数中位相对差'] = float(np.median(np.abs(son - s_off) / np.maximum(np.abs(s_off), 1e-12)))
    nd = f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    M = []
    for nm, s, thr in (('B5_20', son, thr_on), ('K1b离线', s_off, thr_off)):
        p, rr, _ = precision_recall_curve(wl, s); pm = SE.pt_metrics(s, pl, sw, {})
        M += [dict(base, 方法=nm, alpha=al, win_AUPRC=float(auc(rr, p)), **{'pt_AUC-ROC': pm['AUC_ROC'], 'pt_VUS-PR': pm['VUS_PR'], 'pt_F1@alpha': prf(s > thr[al], pl)[2]})
              for al in ALPHAS]
    return r, M


def count(D, mets, ours):
    """→ dict(原口径 (赢, 格数), 不重复 (赢, 格数), 逐种子原口径, 逐格表)；D 含 方法 ∈ BASE ∪ ours，基线按 (方法, alpha) 各为一个配置"""
    gm = D.groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
    best = pd.concat([gm.xs(b, level='方法') for b in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
    out = {}
    for o in ours:
        A = gm.xs(o, level='方法').reindex(best.index)
        w = A[mets] > best[mets]
        rk = mets[:3]
        A1 = A[rk].groupby(level=[0, 1]).first()                                  # 我方排序指标三 α 相同，取一个
        assert (A[rk].groupby(level=[0, 1]).nunique() <= 1).all().all(), '我方排序指标随 α 变化'
        b9 = pd.concat([gm.xs(b, level='方法') for b in BASE], keys=BASE)[rk].groupby(level=[1, 2]).max()   # 四基线 × 三 α 的最好者
        b1 = best[rk].xs(1.0, level='alpha')
        wr = A1 > b9.reindex(A1.index); wr1 = A1 > b1.reindex(A1.index); wf = w['pt_F1@alpha']
        out[o] = dict(原口径=(int(w.values.sum()), int(w.size)), 不重复=(int(wr.values.sum() + wf.sum()), int(wr.size + wf.size)),
                      不重复_α1基线=(int(wr1.values.sum() + wf.sum()), int(wr1.size + wf.size)),
                      排序=(int(wr.values.sum()), int(wr.size)), F1=(int(wf.sum()), int(wf.size)),
                      按集=w.sum(1).groupby(level=0).sum().to_dict(), 按集不重复=(wr.sum(1).groupby(level=0).sum() + wf.groupby(level=0).sum()).to_dict())
    return out


if __name__ == '__main__':
    TK = tasks()
    sys.path.insert(0, f'{T}/benchmark/code'); cwd = os.getcwd()
    import summarize; summarize.sliding_cache(sorted({(d, e) for d, e, b, s, p in TK if p is None})); os.chdir(cwd)
    if os.environ.get('REUSE') == '1':                                              # 只重算汇总：读已写出的逐运行表
        C = pd.read_csv(f'{HERE}/验收_逐运行一致性.csv'); Mo = pd.read_csv(f'{HERE}/验收_逐运行指标.csv')
    else:
        with Pool(32) as p:
            O = p.map(job, TK, chunksize=2)
        C = pd.DataFrame([o[0] for o in O]); Mo = pd.DataFrame(sum([o[1] for o in O], []))
        C.to_csv(f'{HERE}/验收_逐运行一致性.csv', index=False); Mo.to_csv(f'{HERE}/验收_逐运行指标.csv', index=False)
    print('#### 0. 覆盖：任务', len(TK), '缺失', int(C['缺失'].sum()))
    C = C[C['缺失'] == 0]
    C['组'] = np.where(C['集'].isin(PUB), '主表', np.where(C['集'].isin(EXT), 'MSL/SMAP', '现场'))

    print('\n#### 1. 授权一致性（在线 ã vs 离线 K1b）')
    g = C.groupby(['组', '骨干'])
    print(pd.DataFrame({'运行': g.size(), '验证不一致单元': g['授权不一致_验证'].sum(), '验证单元': g['授权单元_验证'].sum(),
                        '测试不一致单元': g['授权不一致_测试'].sum(), '测试单元': g['授权单元_测试'].sum(),
                        '有不一致的运行': g.apply(lambda x: int(((x['授权不一致_验证'] + x['授权不一致_测试']) > 0).sum())),
                        '相对G2翻转比(测试,均值)': g['相对G2翻转_测试'].mean()}).to_string())
    print('\n#### 2. 阈值与分数（在线 vs 离线）')
    print(g[['阈值相对差_α1', '验证分数最大差_相对尺度', '分数最大差_相对尺度']].agg(['median', 'max']).to_string())
    print('\n#### 3. 适应轨道（在线 vs B5_19_evid 导出 = B5_14 轨道）：R、dl²、动态区间的最大差')
    cols = [c for c in C.columns if c.startswith('轨道_')]
    print(g[cols].max().T.to_string())
    print('TimesNet 运行是否全部严格推理：', bool(C[C['骨干'] == 'TIMESNET']['strict'].all()))
    print('\n#### 3b. 运行耗时（标定 + 全部测试批，含骨干前向与保序流反向；GPU 与他人任务共享，仅供量级参考）')
    C['毫秒每批'] = 1000 * C['秒'] / C['批数'].clip(lower=1)
    print(C.groupby(['组', '骨干'])[['秒', '批数', '毫秒每批']].median().round(1).to_string())

    print('\n#### 4. 计格：在线 B5_20 vs 离线 K1b（同一套计格；三种子平均）')
    s16 = pd.read_csv(f'{T}/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv', low_memory=False)
    s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
    Bx = pd.read_csv(f'{T}/诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False)
    com = Bx[Bx['公共']][['集', '实体']].drop_duplicates()
    Kx = Bx[Bx['公共'] & (Bx['分支'] == 'K1b')].assign(方法='K1b离线')                 # 离线 K1b 全集（Step 19 同一脚本，TimesNet 齐全）
    Bx = Bx[Bx['公共'] & Bx['分支'].isin(BASE)].rename(columns={'分支': '方法'})
    s14 = pd.read_csv(f'{T}/诊断/2612111654_时间记忆/逐任务指标.csv', low_memory=False)
    s14 = s14[(s14['阶段'] == 'full') & (s14['分支'] == 'K0')].rename(columns={'分支': '方法'}).assign(方法='B5_14')
    s14x = pd.read_csv(f'{T}/诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False)
    s14x = s14x[s14x['公共'] & (s14x['分支'] == 'B5_14(K0)')].assign(方法='B5_14')
    K = ['方法', '集', '实体', '骨干', '种子', 'alpha']
    # 12-12：MSL/SMAP 有 122 个 TimesNet 运行的骨干检查点只在 A3 上（未拉回），在线 B5_20 缺这些运行。
    # 全集组只计导出齐全的离线 K1b 与 B5_14；配对组把全部方法限制在在线已完成的运行上，供在线/离线逐格对照。
    groups = {'主表五集': (PUB, MP), 'MSL+SMAP（四骨干公共通道，全集；在线缺 TimesNet 运行，只计离线 K1b 与 B5_14）': (EXT, MP),
              'MSL+SMAP（四骨干公共通道，仅在线已完成运行的配对子集）': ('EXTm', MP), '现场 v3.3': (None, MF)}
    for nm, (dsl, mets) in groups.items():
        ours = ['B5_20', 'K1b离线', 'B5_14']
        if dsl is None:
            o = Mo[~Mo['集'].isin(PUB + EXT)]; b = s16[~s16['集'].isin(PUB)]; k = s14[~s14['集'].isin(PUB)]
        elif dsl in (EXT, 'EXTm'):
            o = Mo[Mo['集'].isin(EXT)].merge(com, on=['集', '实体']); b = Bx; k = s14x
            if dsl == 'EXTm':
                key = o[o['方法'] == 'B5_20'][['集', '实体', '骨干', '种子']].drop_duplicates()
                o, b, k = (x.merge(key, on=['集', '实体', '骨干', '种子']) for x in (o, b, k))
            else:
                ours = ['K1b离线', 'B5_14']; o = Kx
        else:
            o = Mo[Mo['集'].isin(PUB)]; b = s16[s16['集'].isin(PUB)]; k = s14[s14['集'].isin(PUB)]
        D = pd.concat([o[K + mets], b[K + mets], k[K + mets]], ignore_index=True)
        print(f'   [{nm}] 运行数', D[D.alpha == 1.0].groupby(['方法', '骨干']).size().unstack('骨干').to_dict('index'))
        res = count(D, mets, ours)
        print(f'-- {nm}')
        for m, v in res.items():
            print(f'   {m}: 原口径 {v["原口径"][0]}/{v["原口径"][1]}；不重复 {v["不重复"][0]}/{v["不重复"][1]}（排序 {v["排序"][0]}/{v["排序"][1]} + F1 {v["F1"][0]}/{v["F1"][1]}；'
                  f'排序指标只对 α=1 基线 {v["不重复_α1基线"][0]}/{v["不重复_α1基线"][1]}）  按集 {v["按集"]}  按集不重复 {v["按集不重复"]}')
        for s in (0, 1, 2):
            rs = count(D[D['种子'] == s], mets, [ours[0], 'B5_14'])
            print(f'   种子 {s}: ' + '；'.join(f'{m} 原口径 {v["原口径"][0]}、不重复 {v["不重复"][0]}' for m, v in rs.items()))
        if 'B5_20' not in ours:
            continue
        gm = D[D['方法'].isin(['B5_20', 'K1b离线'])].groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
        diff = (gm.xs('B5_20', level='方法') - gm.xs('K1b离线', level='方法')).abs()
        print('   在线 − 离线 指标最大绝对差', diff.max().round(6).to_dict())
