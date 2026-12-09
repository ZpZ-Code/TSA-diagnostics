"""Step 8 分析：由 results/A1/B5_10_respw/{raw,xchan} 生成本目录三个数据文件。  python analyze_rw.py

  逐任务指标.csv   每个（任务, 分支 P0–P4, α）一行：主表口径点级 AUROC / AUPRC / VUS-PR / F1@α（阈值 = 本分支验证分数 (100−α) 分位），
                   窗口正常误报率 / 检出率、召回@误报1%（事后诊断）；持续异常段（≥ 512 窗）四分段超验证 99 分位比例；
                   水平证据项（分数 − R）在正常 / 异常窗口的中位数；核对量。
  响应矩阵.csv     每个任务一行：G（δ = 0.25）的特征值统计（最大 / 中位 / 最小、≥1 与 ≤0.05 的比例、参与率有效秩）、对角均值、
                   非对角能量占比、跨通道输出能量占比（xchan）；W 的对角统计、‖W − I‖；δ = 0.5 与两半校准窗口的稳定性；
                   在线状态（测试流 25 / 50 / 75% 处）适配后路径的 G 与 W 的变化；计算开销。
  逐任务特征值.csv 每个（任务, δ）一行：G 的全部特征值（升序，分号分隔），供作图与复核。"""
import glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_10_respw/raw'
sys.path.insert(0, f'{T}/benchmark/code'); sys.path.insert(0, f'{T}/baselines/A1/B5_10_respw')
ALPHAS = (0.5, 1.0, 5.0)
BR = ('P0', 'P1', 'P2', 'P3', 'P4')


def wfg(G):
    lam, V = torch.linalg.eigh(G.double())
    return (V * torch.clamp(1 - lam, min=0)) @ V.T, lam


def scores(R, q, W):
    C = q.shape[1]; E = (q ** 2).mean(1); dW = torch.diagonal(W)
    return dict(P0=R, P1=R + E, P2=R + dW.mean() * E, P3=R + (q ** 2 * dW).sum(1) / C, P4=R + torch.einsum('ni,ij,nj->n', q, W, q) / C)


def fro(A):
    return float(torch.linalg.matrix_norm(A.double()))


def task(f):
    from metrics import point_scores, get_metrics, prf
    name = os.path.basename(f)[:-3]; bb = name.rsplit('_', 1)[1]; ds = name.split('_', 1)[0]; ent = name[len(ds) + 1:-(len(bb) + 1)]
    Z = torch.load(f, weights_only=False)
    C = Z['n_var']; G = Z['G'][0.25].double(); W, lam = wfg(G)
    q, R = {ph: Z['q'][ph].double() for ph in ('val', 'test')}, {ph: Z['R'][ph].double() for ph in ('val', 'test')}
    t0 = time.time(); S = {ph: scores(R[ph], q[ph], W) for ph in ('val', 'test')}; t_score = time.time() - t0
    S = {ph: {k: v.numpy() for k, v in d.items()} for ph, d in S.items()}
    wl = Z['labels'].astype(int); nrm, ano = wl == 0, wl == 1
    nd = f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}'
    pl = np.load(f'{nd}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    ref = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)['test']
    on = Z['test'].astype(np.float64)
    chk = dict(P1与在线分数最大相对差=float(np.max(np.abs(S['test']['P1'] - on) / (np.abs(on) + 1e-6))),
               在线分数与Step5最大相对差=float(np.max(np.abs(on - ref) / (np.abs(ref) + 1e-6))),
               q平方与原水平证据最大绝对差_运行内=float(Z['qerr']))
    dd = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(dd == 1)[0], np.where(dd == -1)[0]
    segs = [(a, b) for a, b in zip(st, en) if b - a >= 512]
    rows = []
    for k in BR:
        s, v = S['test'][k], S['val'][k]
        ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
        lv = s - S['test']['P0']
        seg = {}
        if segs:
            thr99 = np.percentile(v, 99)
            for j in range(4):
                seg[f'持续段第{j + 1}四分段超验证99比例'] = float(np.mean([(s[np.linspace(a, b, 5).astype(int)[j]:np.linspace(a, b, 5).astype(int)[j + 1]] > thr99).mean() for a, b in segs]))
        base = dict(数据集=ds, 骨干=bb, 分支=k, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                    **{'召回@误报1%': float((s[ano] > np.quantile(s[nrm], 0.99)).mean())},
                    水平项中位数_正常窗=float(np.median(lv[nrm])), 水平项中位数_异常窗=float(np.median(lv[ano])),
                    水平项非零比例_正常窗=float((lv[nrm] > 0).mean()), 水平项非零比例_异常窗=float((lv[ano] > 0).mean()),
                    持续段数=len(segs), **seg, **chk)
        for al in ALPHAS:
            thr = float(np.percentile(v, 100 - al))
            rows.append(dict(**base, alpha=al, 点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[nrm] > thr).mean()), 检出率=float((s[ano] > thr).mean())))
    # ---- 响应矩阵 ----
    lamn = lam.numpy(); off = G - torch.diag(torch.diagonal(G))
    W05, lam05 = wfg(Z['G'][0.5]); Wa, _ = wfg(Z['G_half'][0]); Wb, _ = wfg(Z['G_half'][1])
    I = torch.eye(C, dtype=torch.float64)
    xr = {}
    xf = f'{T}/results/A1/B5_10_respw/xchan/{name}.pt'
    if os.path.isfile(xf):
        X = torch.load(xf, weights_only=False)
        tot = (X['self'] + X['cross']).sum()
        xr = dict(跨通道输出能量占比=float(X['cross'].sum() / tot) if tot > 0 else np.nan, 跨通道复核误差=X['diag_err'])
    r = dict(数据集=ds, 骨干=bb, C=C, G对角均值=float(torch.diagonal(G).mean()), G特征值最大=float(lamn.max()), G特征值中位=float(np.median(lamn)),
             G特征值最小=float(lamn.min()), 特征值不小于1比例=float((lamn >= 1).mean()), 特征值不大于0点05比例=float((lamn <= 0.05).mean()),
             有效秩_参与率=float(lamn.clip(0).sum() ** 2 / (np.square(lamn.clip(0)).sum() + 1e-30)),
             G非对角能量占比=float(fro(off) ** 2 / (fro(G) ** 2 + 1e-30)),
             W对角均值=float(torch.diagonal(W).mean()), W对角最小=float(torch.diagonal(W).min()), W对角最大=float(torch.diagonal(W).max()),
             W与I差_F除以根号C=float(fro(W - I) / np.sqrt(C)), W非对角能量占比=float(fro(W - torch.diag(torch.diagonal(W))) ** 2 / (fro(W) ** 2 + 1e-30)),
             δ稳定性_G相对差=float(fro(Z['G'][0.5].double() - G) / max(fro(G), 1e-12)), δ稳定性_W相对差=float(fro(W05 - W) / max(fro(W), 1e-12)),
             两半稳定性_W相对差=float(fro(Wa - Wb) / max(fro(W), 1e-12)), **xr,
             计时_响应矩阵秒=float(Z['t_gram']), 计时_五分支评分秒=t_score, 每窗额外乘法数_P4=C * C + C)
    for i, o in enumerate(Z['online']):
        for nm, Go in (('源域窗口', o['G_src']), ('当前测试批', o['G_batch'])):
            Wo, lo = wfg(Go)
            r[f'在线{i + 1}_{nm}_G特征值最大'] = float(lo.max()); r[f'在线{i + 1}_{nm}_G对角均值'] = float(torch.diagonal(Go.double()).mean())
            r[f'在线{i + 1}_{nm}_W相对差'] = float(fro(Wo - W) / max(fro(W), 1e-12))
        r[f'在线{i + 1}_批序号'] = o['t']; r[f'在线{i + 1}_offset非零通道数'] = o['offset_nz']
    ev = [dict(数据集=ds, 骨干=bb, δ=d, 特征值=';'.join(f'{v:.5g}' for v in torch.linalg.eigvalsh(Z['G'][d].double()).numpy())) for d in (0.25, 0.5)]
    return rows, [r], ev


def main():
    fs = sorted(glob.glob(f'{RAW}/*.pt'))
    with Pool(int(os.environ.get('W', 20))) as p:
        res = p.map(task, fs)
    for i, fn in enumerate(('逐任务指标.csv', '响应矩阵.csv', '逐任务特征值.csv')):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(f'{HERE}/{fn}', index=False)
    print('tasks', len(fs))


if __name__ == '__main__':
    main()
