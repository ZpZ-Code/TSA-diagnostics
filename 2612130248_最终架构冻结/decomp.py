"""退化分解（只解释局限，不据此改算法）：python decomp.py > 分解.txt
每次运行比较三种测试窗口分数（同一轨道、同一严格口径）：
  NoTTA   冻结骨干、不适应的基准分数（TimesNet 为 strict_tn 逐样本选周期）
  R       最终架构的适配残差项：export.npz 的 R 的通道平均（B5_14 轨道 = B5_20 轨道；R 不含水平证据）
  R+E     最终架构完整评分 S = R + (1 − ã_K1b)·dl²（K1b，Step 19 同一离线脚本；与 B5_20 在线一致性见本目录验收）
"NoTTA → R" 合并了坐标适配（offset、保序流）与残差度量的差别（R 在适配坐标下按局部斜率换回原始单位，基准 NoTTA 为骨干重构误差）；
"R → R+E" 只是水平证据（K1b 授权下释放的 dl²）的贡献。
排序指标（窗口 AUPRC、点 AUROC、点 VUS-PR）与 α 无关，各只计一次；F1 取三个 α 的平均。阈值为各分数自身验证分数的 (100−α) 分位。
数据：MSL / SMAP 四骨干公共通道（诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv 的 NoTTA、K1b 行）；
     主表五集作对照（Step 19 逐任务指标.csv 的 K1b 行 + Step 16 严格轨道 NoTTA）。R 由 B5_19_evid 导出新算。"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/诊断/2612101417_主线完整验收')
EV = f'{T}/results/A1/B5_19_evid'; RES = f'{T}/results'
ALPHAS = (0.5, 1.0, 5.0); WIN = 10
MP = ['win_AUPRC', 'pt_AUC-ROC', 'pt_VUS-PR', 'pt_F1@alpha']
PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)


def r_job(a):
    from sklearn.metrics import precision_recall_curve, auc
    import strict_eval as SE
    from metrics import prf
    ds, ent, bb, seed = a
    e = np.load(f'{EV}/{ds}/{bb}/seed{seed}/{ent}/export.npz')
    st, sv = e['test_R'].astype(np.float64).mean(1), e['val_R'].astype(np.float64).mean(1)
    nd = f'{RES}/NoTTA/{ds}/{bb}/seed{seed}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    p, r, _ = precision_recall_curve(wl, st); pm = SE.pt_metrics(st, pl, sw, {})
    base = dict(集=ds, 实体=ent, 骨干=bb, 种子=seed, 方法='R', win_AUPRC=float(auc(r, p)), **{'pt_AUC-ROC': pm['AUC_ROC'], 'pt_VUS-PR': pm['VUS_PR']})
    return [dict(base, alpha=al, **{'pt_F1@alpha': prf(st > np.percentile(sv, 100 - al), pl)[2]}) for al in ALPHAS]


def table(D, keys):
    a1 = D[D.alpha == 1.0].groupby(['方法'] + keys + ['种子'])[MP[:3]].mean().groupby(['方法'] + keys).mean()
    f1 = D.groupby(['方法'] + keys + ['种子'])['pt_F1@alpha'].mean().groupby(['方法'] + keys).mean()
    return a1.join(f1)


if __name__ == '__main__':
    K = ['方法', '集', '实体', '骨干', '种子', 'alpha']
    N = pd.read_csv(f'{T}/诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False)
    N = N[N['公共'] & N['分支'].isin(['NoTTA', 'K1b'])].rename(columns={'分支': '方法'})
    M = pd.read_csv(f'{T}/诊断/2612111654_时间记忆/逐任务指标.csv', low_memory=False)
    M = M[(M['阶段'] == 'full') & M['集'].isin(PUB) & (M['分支'] == 'K1b')].rename(columns={'分支': '方法'})
    s16 = pd.read_csv(f'{T}/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv', low_memory=False)
    s16 = s16[(s16['轨道'] == '严格') & (s16['方法'] == 'NoTTA')].merge(M[['集', '实体', '骨干', '种子']].drop_duplicates(), on=['集', '实体', '骨干', '种子'])
    jobs = sorted({tuple(x) for x in pd.concat([N, M])[['集', '实体', '骨干', '种子']].drop_duplicates().itertuples(index=False)})
    sys.path.insert(0, f'{T}/benchmark/code'); cwd = os.getcwd()
    import summarize; summarize.sliding_cache(sorted({(d, e) for d, e, _, _ in jobs})); os.chdir(cwd)
    with Pool(24) as p:
        R = pd.DataFrame(sum(p.map(r_job, jobs, chunksize=4), []))
    D = pd.concat([N[K + MP], M[K + MP], s16[K + MP], R[K + MP]], ignore_index=True)
    D['方法'] = D['方法'].replace({'K1b': 'R+E'})
    D.to_csv(f'{HERE}/分解_逐运行.csv', index=False)
    print('运行数', D.groupby(['集', '方法']).size().unstack('方法').to_dict())

    print('\n#### 1. 集 × 骨干：NoTTA / R / R+E（通道或实体平均 → 三种子平均；排序指标不依赖 α，F1 为三 α 平均）')
    tb = table(D, ['集', '骨干'])
    for m in MP:
        u = tb[m].unstack('方法')[['NoTTA', 'R', 'R+E']]
        u['坐标适配 R−NoTTA'] = u['R'] - u['NoTTA']; u['水平证据 (R+E)−R'] = u['R+E'] - u['R']; u['合计 (R+E)−NoTTA'] = u['R+E'] - u['NoTTA']
        print(f'-- {m}'); print(u.round(4).to_string())

    print('\n#### 2. 按集（四骨干等权平均）')
    ts = tb.groupby(['方法', '集']).mean()
    for m in MP:
        u = ts[m].unstack('方法')[['NoTTA', 'R', 'R+E']]
        u['R−NoTTA'] = u['R'] - u['NoTTA']; u['(R+E)−R'] = u['R+E'] - u['R']
        print(f'-- {m}'); print(u.round(4).to_string())

    print('\n#### 3. MSL / SMAP 逐通道（窗口 AUPRC，α 无关；三种子 × 四骨干平均）：K1b 相对 NoTTA 的变化拆成两段')
    E = D[D['集'].isin(['MSL', 'SMAP']) & (D.alpha == 1.0)]
    c = E.groupby(['集', '实体', '方法'])['win_AUPRC'].mean().unstack('方法')
    c['R−NoTTA'] = c['R'] - c['NoTTA']; c['(R+E)−R'] = c['R+E'] - c['R']; c['合计'] = c['R+E'] - c['NoTTA']
    for ds, g in c.groupby(level='集'):
        g = g.droplevel(0)
        bad = g[g['合计'] < -0.02]
        print(f'-- {ds}: {len(g)} 通道；合计下降 > 0.02 的 {len(bad)} 个，其中主要来自坐标适配（|R−NoTTA| > |(R+E)−R|）的 {int((bad["R−NoTTA"].abs() > bad["(R+E)−R"].abs()).sum())} 个')
        print(f'   全部通道求和：R−NoTTA {g["R−NoTTA"].sum():+.3f}，(R+E)−R {g["(R+E)−R"].sum():+.3f}；下降通道求和：R−NoTTA {bad["R−NoTTA"].sum():+.3f}，(R+E)−R {bad["(R+E)−R"].sum():+.3f}')
        print(g.sort_values('合计')[['NoTTA', 'R', 'R+E', 'R−NoTTA', '(R+E)−R', '合计']].round(3).to_string())
