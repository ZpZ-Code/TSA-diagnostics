"""D0（单用 E）的并列值核查：python ties_check.py > 并列值核查.txt
E 在大多数窗口上为 0，precision_recall_curve 的梯形面积在大量并列时偏高（全并列时约为 (1 + 异常比例)/2）。
对主表 384 个运行，比较窗口 AUPRC（梯形，与计格口径相同）与平均精度 AP（阶梯求和，对并列处理正确），并报告 D0 = 0 的窗口比例。"""
import glob, os, numpy as np, pandas as pd
from multiprocessing import Pool
T = '/data/datasets/zpz/warehouse/TSA'
RUNS_DIR = '/data/datasets/zpz/warehouse/TSA/results/A1/Step24_cproj/runs'   # 逐运行结果（12-13 从报告目录移到 results/）


def job(p):
    from sklearn.metrics import precision_recall_curve, auc, average_precision_score
    q = p.split('/'); ds, bb, sd, ent = q[-4], q[-3], int(q[-2][4:]), q[-1][:-4]
    z = np.load(p); wl = np.load(f'{T}/results/{"strict_tn/" if bb == "TIMESNET" else ""}NoTTA/{ds}/{bb}/seed{sd}/{ent}/test_labels.npy').astype(int)
    out = dict(集=ds, 骨干=bb, 异常比例=wl.mean(), D0为0的窗口比例=float((z['test_D0'] == 0).mean()))
    for b in ('C1', 'C2', 'D0', 'D1'):
        s = z[f'test_{b}'].astype(np.float64); pr, rc, _ = precision_recall_curve(wl, s)
        out[f'{b}_AUPRC梯形'] = float(auc(rc, pr)); out[f'{b}_AP'] = float(average_precision_score(wl, s))
    return out


if __name__ == '__main__':
    P = [p for p in glob.glob(f'{RUNS_DIR}/*/*/seed*/*.npz') if p.split('/')[-4] in ('SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP')]
    with Pool(32) as pool:
        D = pd.DataFrame(pool.map(job, P))
    pd.set_option('display.width', 200)
    g = D.groupby(['集', '骨干']).mean().groupby('集').mean()
    g.loc['平均'] = g.mean()
    print(f'主表 {len(D)} 个运行；按集（四骨干、三种子、实体平均）'); print(g.round(4).to_string())
