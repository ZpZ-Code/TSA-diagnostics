"""Step 13 离线分析（测试标签只在这里用于评价）：python analyze_xa.py → 逐任务指标.csv、逐任务状态与授权.csv、交互效应.csv

逐任务指标.csv        每个（任务, 变体, α）：点级 AUROC / AUPRC / VUS-PR、F1@α（主表口径）、窗口级误报率（正常窗超阈比例）与检出率。
逐任务状态与授权.csv  每个（任务, 变体）：
  实际更新率        跟随 / 扩展动作在 全正常批 / 混合批 / 全异常批 上的比例（批 × 通道）
  跨视角放行        F1 下"跟随只因区间已被扩展"（a=1 而静态区间判决 a_static=0）的比例
  持续段共同漂移    长度 ≥512 窗的异常段，取段内完整批；以段起点的状态为反事实参照：
                      区间放行跟随 = 跟随 且 vm 不在段起点区间内（只因段内扩展才被放行）
                      跟随放行扩展 = 扩展 且 批水平不在以段起点 m 为中心的带内（只因跟随器段内移动才被放行）
                      起点双拒比例 = 段起点批上 a=0 且 κ=0 的通道比例；其中全段双拒（m、区间都不动）的比例
                      m 漂移 = |m(段末) − m(段起)| / sd0 的通道中位；区间加宽 = 段末与段起有效区间宽度差（对数振幅）
                      恢复期误报 = 段结束后 4 批内正常窗口超阈（α=1）比例
                      段内四分段：R/R0、E、S/阈值超出比例
  正常适应          正常窗 R/R0 中位、正常窗 E>0 比例、正常窗误报率（α=1）
  保序流授权        ω 在正常窗 / 异常窗 / 持续段内的比例；与 F1A2 的 ω 是否逐窗口相同（相依见证只读原始数据）
交互效应.csv          每个（任务, 指标, 对比）一行：主效应与 2×2 交互对比（见 summarize_xa.py）"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = '/data/datasets/zpz/warehouse/TSA'
RAW = f'{T}/results/A1/B5_15_xauth/raw'
sys.path.insert(0, f'{T}/benchmark/code')
sys.path.insert(0, f'{T}/baselines/A1/B5_14_arch')
V = ['F1A2', 'F1A1', 'F1A3', 'F2A1', 'F2A2', 'F2A3', 'R']
ALPHAS = (0.5, 1.0, 5.0); B = 256; SEGMIN = 512; POST = 4
TASKS = [(d, e, b) for d, e in (('GECCO', 'GECCO'), ('PUMP', 'PUMP'), ('SMD', 'machine-1-1'), ('PSM', 'PSM'), ('SWaT', 'SWaT'))
         for b in ('MLP', 'TIMESNET', 'PATCHTST', 'ITRANSFORMER')]


def load(ds, ent, bb, v):
    return torch.load(f'{RAW}/{v}/{ds}_{ent}_{bb}.pt', weights_only=False)


def metrics(args):
    from metrics import point_scores, get_metrics, prf
    ds, ent, bb, v = args
    z = load(ds, ent, bb, v)
    pl = np.load(f'{T}/results/NoTTA/{ds}/{bb}/seed0/{ent}/point_labels.npy').astype(int)
    sw = json.load(open(f'{T}/results/summary/sliding_window.json'))[f'{ds}|{ent}']
    s, val = z['test'].astype(np.float64), z['val'].astype(np.float64); wl = z['labels'].astype(int)
    ps = point_scores(s, len(pl)); m = get_metrics(ps, pl, slidingWindow=int(sw), pred=None)
    rows = []
    for al in ALPHAS:
        thr = float(np.percentile(val, 100 - al))
        rows.append(dict(数据集=ds, 骨干=bb, 变体=v, alpha=al, 点AUROC=float(m['AUC-ROC']), 点AUPRC=float(m['AUC-PR']), 点VUS_PR=float(m['VUS-PR']),
                         点F1_alpha=prf(ps > thr, pl)[2], 误报率=float((s[wl == 0] > thr).mean()), 检出率=float((s[wl == 1] > thr).mean())))
    return rows


def segments(ano):
    d = np.diff(np.concatenate([[0], ano.astype(int), [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a, b) for a, b in zip(st, en) if b - a >= SEGMIN]


def state(args):
    from core import data as PD
    from core.backbones import INPUT_WIN
    from core.ops import batch_level
    ds, ent, bb = args
    D = PD.load_entity(ds, ent, INPUT_WIN[bb]); X = D['test']
    lvl = torch.stack([batch_level(X[i:i + B]) for i in range(0, len(X), B)]).numpy()       # 批水平（与在线计算相同）
    A = torch.load(f'{T}/results/atten_2612091505/raw/{ds}_{ent}_{bb}.pt', weights_only=False)
    R0 = torch.cat([b['r0'] for b in A['rec']['test']]).double().mean(1).numpy()
    Z = {v: load(ds, ent, bb, v) for v in V}
    wl = Z['F1A2']['labels'].astype(int); nrm, ano = wl == 0, wl == 1; N = len(wl)
    nb = int(np.ceil(N / B)); frac = np.array([wl[i * B:(i + 1) * B].mean() for i in range(nb)])
    cls = np.where(frac == 0, '全正常批', np.where(frac == 1, '全异常批', '混合批'))
    segs = segments(ano)
    inseg = np.zeros(N, bool)
    for a, b in segs:
        inseg[a:b] = True
    om0 = Z['F1A2']['omega'].numpy()
    rows = []
    for v, z in Z.items():
        s, val = z['test'].astype(np.float64), z['val'].astype(np.float64); thr = float(np.percentile(val, 99))
        fo, ad = z['follow'].numpy(), z['admit'].numpy(); a, kp, ast = z['a'].numpy(), z['kappa'].numpy(), z['a_static'].numpy()
        m, sd, vlo, vhi, vm = (z[k].numpy() for k in ('m', 'sd', 'vlo', 'vhi', 'vm')); zc, sd0 = z['z'].numpy(), z['sd0'].numpy()
        Rt, Et, om = z['R'].double().numpy(), z['E'].double().numpy(), z['omega'].numpy()
        r = dict(数据集=ds, 骨干=bb, 变体=v, 持续段数=len(segs), 源域跟随放行率=float(z['p_follow'].mean()), 源域扩展放行率=float(z['p_admit'].mean()))
        for c in ('全正常批', '混合批', '全异常批'):
            k = cls == c
            r[f'跟随率_{c}'] = float(fo[k].mean()) if k.any() else np.nan
            r[f'扩展率_{c}'] = float(ad[k].mean()) if k.any() else np.nan
            r[f'振幅判决a_{c}'] = float(a[k].mean()) if k.any() else np.nan
            r[f'水平判决κ_{c}'] = float(kp[k].mean()) if k.any() else np.nan
            r[f'跟随只因区间扩展_{c}'] = float(((fo == 1) & (a == 1) & (ast == 0))[k].mean()) if k.any() and v.startswith('F1') else np.nan
        r['跟随率'] = float(fo.mean()); r['扩展率'] = float(ad.mean())
        r['最终区间宽度增量'] = float(((vhi[-1] - vlo[-1]) - (z['v_hi'].numpy() - z['v_lo'].numpy())).mean())
        # ---- 持续段 ----
        acc = dict(区间放行跟随=[], 跟随放行扩展=[], 双向放行通道=[], 起点双拒=[], 全段双拒且冻结=[], m漂移=[], 区间加宽=[], 段内跟随率=[], 段内扩展率=[], 恢复期误报=[])
        q = {f'段内第{j + 1}四分段_{k}': [] for j in range(4) for k in ('R比R0', 'E', '超阈比例')}
        for a_, b_ in segs:
            bs = [b for b in range(nb) if b * B >= a_ and (b + 1) * B <= b_]
            if len(bs) >= 2:
                s0, e0 = bs[0], bs[-1]
                Vlo, Vhi, ms = vlo[s0], vhi[s0], m[s0]
                acf = np.stack([(vm[b] >= Vlo) & (vm[b] <= Vhi) for b in bs]); kcf = np.stack([np.abs(lvl[b] - ms) <= zc * sd[b] for b in bs])
                F, Ad = fo[bs], ad[bs]
                e1 = (F == 1) & ~acf; e2 = (Ad == 1) & ~kcf
                acc['区间放行跟随'].append(e1.mean()); acc['跟随放行扩展'].append(e2.mean())
                acc['双向放行通道'].append((e1.any(0) & e2.any(0)).mean())
                rej0 = (a[s0] == 0) & (kp[s0] == 0); acc['起点双拒'].append(rej0.mean())
                allrej = ((a[bs] == 0) & (kp[bs] == 0)).all(0)
                if v == 'F1A2' and allrej.any():
                    frozen = np.all(m[bs][:, allrej] == ms[allrej]) and np.all(vlo[bs][:, allrej] == Vlo[allrej]) and np.all(vhi[bs][:, allrej] == Vhi[allrej])
                    acc['全段双拒且冻结'].append(float(frozen))
                acc['m漂移'].append(np.median(np.abs(m[e0] - ms) / sd0)); acc['区间加宽'].append(((vhi[e0] - vlo[e0]) - (Vhi - Vlo)).mean())
                acc['段内跟随率'].append(F.mean()); acc['段内扩展率'].append(Ad.mean())
            post = np.arange(b_, min(N, b_ + POST * B)); post = post[nrm[post]]
            if len(post):
                acc['恢复期误报'].append((s[post] > thr).mean())
            qq = np.linspace(a_, b_, 5).astype(int)
            for j in range(4):
                sl = slice(qq[j], qq[j + 1])
                q[f'段内第{j + 1}四分段_R比R0'].append(np.median(Rt[sl] / np.maximum(R0[sl], 1e-12)))
                q[f'段内第{j + 1}四分段_E'].append(np.mean(Et[sl])); q[f'段内第{j + 1}四分段_超阈比例'].append(np.mean(s[sl] > thr))
        for k, x in {**acc, **q}.items():
            r[k] = float(np.mean(x)) if len(x) else np.nan
        # ---- 正常适应 ----
        r['正常窗R比R0中位'] = float(np.median(Rt[nrm] / np.maximum(R0[nrm], 1e-12)))
        r['正常窗E大于0比例'] = float((Et[nrm] > 0).mean()); r['异常窗E大于0比例'] = float((Et[ano] > 0).mean()) if ano.any() else np.nan
        r['正常窗误报率_α1'] = float((s[nrm] > thr).mean())
        r['正常窗中E造成的误报'] = float(((s > thr) & (Rt <= thr))[nrm].mean())
        # ---- 保序流授权 ----
        r['ω_正常窗'] = float(om[nrm].mean()); r['ω_异常窗'] = float(om[ano].mean()) if ano.any() else np.nan
        r['ω_持续段内'] = float(om[inseg].mean()) if inseg.any() else np.nan
        r['ω与F1A2逐窗口相同'] = bool(np.array_equal(om, om0))
        rows.append(r)
    return rows


def main():
    with Pool(int(os.environ.get('W', 24))) as p:
        st = p.map(state, TASKS)
        me = p.map(metrics, [(d, e, b, v) for d, e, b in TASKS for v in V])
    S = pd.DataFrame([r for x in st for r in x]); M = pd.DataFrame([r for x in me for r in x])
    S.to_csv(f'{HERE}/逐任务状态与授权.csv', index=False); M.to_csv(f'{HERE}/逐任务指标.csv', index=False)
    # ---- 交互效应（任务级配对）----
    CON = {'振幅授权跟随(F1−F2)|A2': ('F1A2', 'F2A2', None, None),
           '水平授权扩展(A2−A3)|F1': ('F1A2', 'F1A3', None, None),
           '允许扩展(A2−A1)|F1': ('F1A2', 'F1A1', None, None),
           '原版−随机频率对照(F1A2−R)': ('F1A2', 'R', None, None),
           '交互 {F1,F2}×{A2,A3}': ('F1A2', 'F1A3', 'F2A2', 'F2A3'),
           '交互 {F1,F2}×{A2,A1}': ('F1A2', 'F1A1', 'F2A2', 'F2A1'),
           '振幅授权跟随(F1−F2)|A1': ('F1A1', 'F2A1', None, None),
           '振幅授权跟随(F1−F2)|A3': ('F1A3', 'F2A3', None, None),
           '水平授权扩展(A2−A3)|F2': ('F2A2', 'F2A3', None, None)}
    rows = []
    for al in ALPHAS:
        X = M[M.alpha == al].set_index(['数据集', '骨干', '变体'])
        mets = ('点F1_alpha', '误报率') if al != 1.0 else ('点AUROC', '点AUPRC', '点VUS_PR', '点F1_alpha', '误报率')
        for ds, ent, bb in TASKS:
            for met in mets:
                g = lambda v: X.loc[(ds, bb, v), met]
                for name, (p1, p2, p3, p4) in CON.items():
                    val = g(p1) - g(p2) if p3 is None else (g(p1) - g(p2)) - (g(p3) - g(p4))
                    rows.append(dict(数据集=ds, 骨干=bb, alpha=al, 指标=met, 对比=name, 值=float(val)))
    pd.DataFrame(rows).to_csv(f'{HERE}/交互效应.csv', index=False)
    print('done', len(S), len(M), len(rows))


if __name__ == '__main__':
    main()
