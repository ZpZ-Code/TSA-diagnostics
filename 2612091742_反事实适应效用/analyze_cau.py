"""Step 7 反事实适应效用学习：由 results/A1/B5_9_cau/raw/<策略>/*.pt 生成本目录三个数据文件。  python analyze_cau.py

  源域效用.csv  每个（任务, 策略 U1/U2, 学习/留出）一行：样本数、效用目标分布（正 / 零 / 负比例、分位数）、重构分量非零比例与幅度占比；
                在 y ≠ 0 的样本上：策略的符号准确率、平衡准确率、Spearman(ŷ, y)，以及恒放行 / 恒拒绝 / B5_8 规则 (u=a) 的符号准确率；
                实现效用：mean(y·u)（原尺度，受重尾主导）与 mean(symlog(y)·u)（压缩尺度），策略 vs 恒放行 / 恒拒绝 / u=a / 先知；
                压缩尺度增益 = (策略 − 最佳常量) / (先知 − 最佳常量)。
  逐任务指标.csv 每个（任务, 策略, α）一行：主表口径点级 AUROC / AUPRC / VUS-PR / F1@α，窗口误报率 / 检出率，固定误报率召回，核对量。
  逐任务状态.csv 每个（任务, 策略）一行：测试动作分布（放行比例；全正常批 / 含异常批；与振幅判决一致率）、
                持续异常段（≥ 512 窗）的状态污染（段内批的放行比例、m 在段内的漂移 |Δm|/sd0 的通道中位数、段末四分段分数超验证 99 分位比例、
                E 非零比例），计时与参数量。"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_9_cau/raw'
sys.path.insert(0, f'{T}/benchmark/code')
POL = ('U0', 'U1', 'U2', 'CU', 'CH')
ALPHAS = (0.5, 1.0, 5.0)
B = 256


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def src_rows(Z, ds, bb, pol):
    from scipy.stats import spearmanr
    rows = []
    for sp, D in Z['src_raw'].items():
        y = D['y'].double().numpy(); yh = D['yhat'].double().numpy(); a = D['a'].double().numpy()
        dl, dr = D['dlev'].double().numpy(), D['drec'].double().numpy()
        u = (yh > 0).astype(float); nz = y != 0; pos = y > 0
        acc = lambda v: float(((v[nz] > 0) == pos[nz]).mean())
        bal = float(0.5 * ((u[nz & pos] > 0).mean() + (u[nz & ~pos] == 0).mean())) if (nz & pos).any() and (nz & ~pos).any() else np.nan
        sy = symlog(y)
        uc = dict(策略=float((sy * u).mean()), 恒放行=float(sy.mean()), 恒拒绝=0.0, 振幅规则=float((sy * a).mean()), 先知=float(np.clip(sy, 0, None).mean()))
        best = max(uc['恒放行'], 0.0)
        rows.append(dict(数据集=ds, 骨干=bb, 策略=pol, 划分={'learn': '学习（训练段）', 'holdout': '留出（验证段）'}[sp],
                         样本数=len(y), 决策时刻数=int(D['n_dec']), 正比例=float(pos.mean()), 零比例=float((~nz).mean()), 负比例=float((y < 0).mean()),
                         y_q05=float(np.quantile(y, .05)), y_q50=float(np.median(y)), y_q95=float(np.quantile(y, .95)),
                         重构分量非零比例=float((dr != 0).mean()), 重构分量幅度占比=float(np.abs(dr).sum() / (np.abs(dr).sum() + np.abs(dl).sum() + 1e-30)),
                         重构分量与水平分量反号比例=float(((dr * dl) < 0)[dr != 0].mean()) if (dr != 0).any() else np.nan,
                         振幅判决放行比例=float(a.mean()), 策略放行比例=float(u.mean()),
                         符号准确率_策略=acc(yh), 平衡准确率_策略=bal, 符号准确率_恒放行=float(pos[nz].mean()), 符号准确率_恒拒绝=float((~pos[nz]).mean()),
                         符号准确率_振幅规则=acc(a - 0.5), Spearman=float(spearmanr(yh[nz], y[nz]).correlation),
                         **{f'压缩效用_{k}': v for k, v in uc.items()}, 压缩效用增益=(uc['策略'] - best) / (uc['先知'] - best + 1e-30),
                         原尺度效用_策略=float((y * u).mean()), 原尺度效用_恒放行=float(y.mean()), 原尺度效用_先知=float(np.clip(y, 0, None).mean())))
    return rows


def task(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb, pols = args
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    ref = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)['test']   # Step 5：B5_8 + G2 在线分数
    mrows, srows, trows = [], [], []
    for pol in pols:
        f = f'{RAW}/{pol}/{ds}_{ent}_{bb}.pt'
        if not os.path.isfile(f):
            continue
        Z = torch.load(f, weights_only=False)
        s, v, wl = Z['test'].astype(np.float64), Z['val'].astype(np.float64), Z['labels'].astype(int)
        nrm, ano = wl == 0, wl == 1
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        chk = dict(与B58G2相关=float(np.corrcoef(s, ref)[0, 1]), 与B58G2最大相对差=float(np.max(np.abs(s - ref) / (np.abs(ref) + 1e-6))))
        rec = {f'召回@误报{int(p * 100)}%': float((s[ano] > np.quantile(s[nrm], 1 - p)).mean()) for p in (0.01, 0.05)}
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            mrows.append(dict(数据集=ds, 骨干=bb, 策略=pol, alpha=al, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                              点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean()), **rec, **chk))
        if Z['src_raw'] is not None:
            srows += src_rows(Z, ds, bb, pol)
        # 动作分布
        dec = Z['dec']['test']; nb = len(dec)
        U = torch.stack([d['u'] for d in dec]).numpy(); A = torch.stack([d['a'] for d in dec]).numpy()
        bano = np.array([ano[i * B:(i + 1) * B].any() for i in range(nb)]); ball = np.array([ano[i * B:(i + 1) * B].all() for i in range(nb)])
        row = dict(数据集=ds, 骨干=bb, 策略=pol, 测试批数=nb, 放行比例=float(U.mean()), 放行比例_全正常批=float(U[~bano].mean()) if (~bano).any() else np.nan,
                   放行比例_含异常批=float(U[bano].mean()) if bano.any() else np.nan, 振幅判决放行比例=float(A.mean()), 与振幅判决一致率=float((U == A).mean()),
                   验证段放行比例=float(torch.stack([d['u'] for d in Z['dec']['val']]).numpy().mean()))
        # 持续异常段的状态污染
        sd0 = Z['sd0'].numpy(); Mb = torch.stack([d['m'] for d in dec]).numpy(); Mt = Z['traj_m'].numpy()     # 决策前 m / 适应后 m
        dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
        segs = [(a, b) for a, b in zip(st, en) if b - a >= 512]
        thr99 = np.percentile(v, 99); E = Z['comp']['test']['E']
        inside_u, drift, last_exc, first_exc, last_E = [], [], [], [], []
        for a, b in segs:
            bi = [i for i in range(nb) if i * B >= a and (i + 1) * B <= b]
            if not bi:
                continue
            inside_u.append(U[bi].mean())
            drift.append(float(np.median(np.abs(Mt[bi[-1]] - Mb[bi[0]]) / sd0)))
            q = np.linspace(a, b, 5).astype(int)
            first_exc.append((s[q[0]:q[1]] > thr99).mean()); last_exc.append((s[q[3]:q[4]] > thr99).mean()); last_E.append((E[q[3]:q[4]] > 0).mean())
        row.update(持续段数=len(inside_u), 段内放行比例=float(np.mean(inside_u)) if inside_u else np.nan,
                   段内m漂移_通道中位数=float(np.mean(drift)) if drift else np.nan,
                   段首四分段超验证99比例=float(np.mean(first_exc)) if first_exc else np.nan,
                   段末四分段超验证99比例=float(np.mean(last_exc)) if last_exc else np.nan,
                   段末四分段E非零比例=float(np.mean(last_E)) if last_E else np.nan,
                   参数量=int(Z['n_params']), **{f'计时_{k}': v for k, v in Z['timing'].items()})
        trows.append(row)
    return mrows, srows, trows


def main():
    tasks = []
    for f in sorted(glob.glob(f'{RAW}/U0/*.pt')):
        name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
        tasks += [(ds, ent, bb, (pol,)) for pol in POL]
    with Pool(int(os.environ.get('W', 24))) as p:
        res = p.map(task, tasks)
    for i, fn in enumerate(('逐任务指标.csv', '源域效用.csv', '逐任务状态.csv')):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(f'{HERE}/{fn}', index=False)
    print('tasks', len(tasks))


if __name__ == '__main__':
    main()
