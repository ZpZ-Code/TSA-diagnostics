"""Step 24 全量验证：python full24.py > 全量.txt（另写 全量_逐运行指标.csv）
每个分支用自己的验证分数取阈值；与 B5_20 冻结验收相同的计格（verify_fz.count：原口径 4 指标 × 3 α；不重复口径 = 排序指标每个（集, 骨干）只计 1 格，
与四基线 × 三 α 共 12 个配置中最好者比较，F1 每 α 计 1 格），三种子平均；基线：Step 16 严格轨道（主表、现场）、MSL/SMAP 四骨干公共通道逐运行表。
C1 = R + E 即冻结的 B5_20（本运行内重算，用来核对与冻结结果一致）；C2 = S_CP；C0、D0、D1 只作诊断。"""
import json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__)); RES = f'{T}/results'
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）
sys.path.insert(0, f'{T}/诊断/2612130248_最终架构冻结'); import verify_fz as VF   # noqa: E402  field_metrics、count、常数
import strict_eval as SE                                                       # noqa: E402
ALPHAS = VF.ALPHAS; WIN = 10; PUB, EXT, BASE = VF.PUB, VF.EXT, VF.BASE
BR = {'C0': 'C0 R', 'C1': 'C1 R+E', 'C2': 'C2 S_CP', 'D0': 'D0 E', 'D1': 'D1 NoTTA+E'}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)


def job(path):
    from sklearn.metrics import precision_recall_curve, auc
    from metrics import prf
    p = path.split('/'); ds, bb, sd, ent = p[-4], p[-3], int(p[-2][4:]), p[-1][:-4]
    z = np.load(path); base = dict(集=ds, 实体=ent, 骨干=bb, 种子=sd); rows = []
    if f'test_chC1' in z.files:                                                      # 现场集：逐通道评测
        for b, nm in BR.items():
            rows += [dict(base, 方法=nm, **x) for x in VF.field_metrics(ds, sd, z[f'test_ch{b}'].astype(np.float64), z[f'val_ch{b}'].astype(np.float64))]
        return rows
    nd = f'{RES}/{"strict_tn/" if bb == "TIMESNET" else ""}NoTTA/{ds}/{bb}/seed{sd}/{ent}'
    wl = np.load(f'{nd}/test_labels.npy').astype(int); pl = np.load(f'{nd}/point_labels.npy').astype(int)[WIN - 1:]
    sw = json.load(open(f'{RES}/summary/sliding_window.json'))[f'{ds}|{ent}']
    for b, nm in BR.items():
        s, sv = z[f'test_{b}'].astype(np.float64), z[f'val_{b}'].astype(np.float64)
        thr = {al: np.percentile(sv, 100 - al) for al in ALPHAS}
        pr, rc, _ = precision_recall_curve(wl, s); pm = SE.pt_metrics(s, pl, sw, {})
        rows += [dict(base, 方法=nm, alpha=al, win_AUPRC=float(auc(rc, pr)), **{'pt_AUC-ROC': pm['AUC_ROC'], 'pt_VUS-PR': pm['VUS_PR'], 'pt_F1@alpha': prf(s > thr[al], pl)[2]})
                 for al in ALPHAS]
    return rows


def absolute(D, mets, ours):
    """按集：我方各分支、NoTTA、逐格最好基线（排序指标取 12 个配置最好，F1 每 α 取最好再平均），四骨干等权、三种子平均"""
    rk = mets[:3]
    gm = D.groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
    rows = {}
    for m in ours + ['NoTTA']:
        x = gm.xs(m, level='方法'); rows[m] = pd.concat([x[rk].groupby(level=[0, 1]).mean(), x['pt_F1@alpha'].groupby(level=[0, 1]).mean()], axis=1)
    bb = pd.concat([gm.xs(b, level='方法') for b in BASE], keys=BASE)
    rows['最好基线'] = pd.concat([bb[rk].groupby(level=[1, 2]).max(), bb['pt_F1@alpha'].groupby(level=[1, 2, 3]).max().groupby(level=[0, 1]).mean()], axis=1)
    return pd.concat(rows, names=['方法'])


if __name__ == '__main__':
    P = sorted(os.path.join(r, f) for r, _, fs in os.walk(f'{RUNS_DIR}') for f in fs if f.endswith('.npz'))
    sys.path.insert(0, f'{T}/benchmark/code'); cwd = os.getcwd(); import summarize
    summarize.sliding_cache(sorted({(p.split('/')[-4], p.split('/')[-1][:-4]) for p in P if not p.split('/')[-4].endswith('_v33')})); os.chdir(cwd)
    with Pool(32) as pool:
        Mo = pd.DataFrame(sum(pool.map(job, P, chunksize=2), []))
    Mo.to_csv(f'{HERE}/全量_逐运行指标.csv', index=False)
    s16 = pd.read_csv(f'{T}/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv', low_memory=False); s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
    Bx = pd.read_csv(f'{T}/诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False)
    com = Bx[Bx['公共']][['集', '实体']].drop_duplicates(); Bx = Bx[Bx['公共'] & Bx['分支'].isin(BASE)].rename(columns={'分支': '方法'})
    fz = pd.read_csv(f'{T}/诊断/2612130248_最终架构冻结/验收_逐运行指标.csv'); fz = fz[fz['方法'] == 'B5_20']           # 冻结 B5_20 正式在线结果
    K = ['方法', '集', '实体', '骨干', '种子', 'alpha']; ours = list(BR.values())
    groups = {'主表五集（核心基准）': (PUB, VF.MP), 'MSL+SMAP（四骨干公共通道，扩展）': (EXT, VF.MP), '现场 v3.3（补充）': (None, VF.MF)}
    print('运行数', Mo[Mo['方法'] == 'C1 R+E'].groupby('集')['实体'].size().to_dict(), '（每个运行 × 3 α）')
    for nm, (dsl, mets) in groups.items():
        if dsl is None:
            o = Mo[~Mo['集'].isin(PUB + EXT)]; b = s16[~s16['集'].isin(PUB)]; f = fz[~fz['集'].isin(PUB + EXT)]
        elif dsl == EXT:
            o = Mo[Mo['集'].isin(EXT)].merge(com, on=['集', '实体']); b = Bx; f = fz[fz['集'].isin(EXT)].merge(com, on=['集', '实体'])
        else:
            o = Mo[Mo['集'].isin(PUB)]; b = s16[s16['集'].isin(PUB)]; f = fz[fz['集'].isin(PUB)]
        key = o[o['方法'] == 'C1 R+E'][['集', '实体', '骨干', '种子']].drop_duplicates()
        full = len(key) == len(b[['集', '实体', '骨干', '种子']].drop_duplicates())
        if not full:                                                                   # 运行不全（MSL/SMAP 的 A3 TimesNet）：全部方法限制到已完成的配对子集
            b = b.merge(key, on=['集', '实体', '骨干', '种子'])
        f = f.merge(key, on=['集', '实体', '骨干', '种子']).assign(方法='B5_20 冻结')
        D = pd.concat([o[K + mets], b[K + mets], f[K + mets]], ignore_index=True)
        print(f'\n######## {nm}：运行 {len(key)}{"（完整）" if full else "（不完整：只计已完成运行的配对子集）"}')
        res = VF.count(D, mets, ours + ['B5_20 冻结'])
        for m, v in res.items():
            print(f'   {m:12s} 原口径 {v["原口径"][0]}/{v["原口径"][1]}；不重复 {v["不重复"][0]}/{v["不重复"][1]}（排序 {v["排序"][0]}/{v["排序"][1]} + F1 {v["F1"][0]}/{v["F1"][1]}）  按集不重复 {v["按集不重复"]}')
        for s in (0, 1, 2):
            if not ((D['种子'] == s) & (D['方法'] == 'C2 S_CP')).any():
                continue
            rs = VF.count(D[D['种子'] == s], mets, ['C1 R+E', 'C2 S_CP'])
            print(f'   种子 {s}: ' + '；'.join(f'{m} 原口径 {v["原口径"][0]}、不重复 {v["不重复"][0]}' for m, v in rs.items()))
        A = absolute(D, mets, ours)
        for c in mets:
            u = A[c].unstack('方法')[ours + ['NoTTA', '最好基线']].groupby(level='集').mean(); u.loc['平均'] = u.mean()
            u['C2−C1'] = u['C2 S_CP'] - u['C1 R+E']; print(f'-- {c}（按集，四骨干平均）'); print(u.round(4).to_string())
        g = A.groupby(['方法', '骨干']).mean()
        print('-- C2 − C1 按骨干（各集等权）'); print((g.xs('C2 S_CP', level='方法') - g.xs('C1 R+E', level='方法')).round(4).to_string())
        # 逐运行 C2 − C1 胜负（排序指标，α=1）
        x = o[o.alpha == 1.0].pivot_table(index=['集', '实体', '骨干', '种子'], columns='方法', values=mets[:3])
        for c in mets[:3]:
            d = x[c]['C2 S_CP'] - x[c]['C1 R+E']
            print(f'   逐运行 {c}：C2 胜 {int((d > 1e-4).sum())} / 负 {int((d < -1e-4).sum())} / 平 {int((d.abs() <= 1e-4).sum())}；中位差 {d.median():+.5f}')
        # C1 与冻结 B5_20 的一致性
        gm = D[D['方法'].isin(['C1 R+E', 'B5_20 冻结'])].groupby(['方法', '集', '骨干', 'alpha', '种子'])[mets].mean()
        print('   本轮 C1 与冻结 B5_20 正式结果（另一次 GPU 运行）的指标最大差：', (gm.xs('C1 R+E', level='方法') - gm.xs('B5_20 冻结', level='方法')).abs().max().round(6).to_dict())
