"""Step 26 第 7 节：最小机制验证（受控干预，只用源域留出的验证段，不用测试标签）。由 clat.py --controlled 调用。
验证段前 ≤ 8192 个窗口（≤ 32 批），从恒等传输状态开始在线运行（先评分、再推断）。起点 t_on = 第 8 批开头（验证段较短时取 1/3 处，按批对齐）。
场景（预先固定）：
  S0 基线（不干预）
  S1 共享水平迁移：t_on 之后全部通道 +3 σ_w（持续）
  S2 共享振幅迁移：t_on 之后全部通道围绕局部水平（64 点居中滑动均值）把波动放大 2 倍（持续；s 的跟随目标 log 2）
  S3 S1 + S2
  S4 局部结构扰动：6 个 32 点区间（起点 = 第 10、13、16、19、22、25 批开头），每个区间随机选一半通道，打乱区间内点的顺序
     （近似保持水平、振幅，只破坏时间结构）；窗口有效尾与被扰动的点相交则标为扰动窗口；只在 L=100 的输入上下文里相交的窗口不参与评价
  S5 S1 + S4
变体：L1（交叉条件）、L0（非交叉联合漂移）；以及 L1 的"朴素响应"B_L = e_w、B_A = e_ℓ（忽略骨干残差与跨特征响应），用于检验骨干响应建模是否影响推断。
"""
import json, os

import numpy as np
import torch

import clat as CL

LEVEL, AMP_RATIO = 3.0, 2.0      # 水平 +3 σ_w；振幅 ×2（s 的跟随目标 = log 2）
N_MAX = 8192


def build(raw, L, new):
    return CL.Stream(raw['va_ctx'], raw['tr_pts'], new, L)


def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float('nan')


def main(ds, ent, bb, seed):
    D, f, S, raw, L = CL.setup(ds, ent, bb, seed); ws0 = CL.wsum(f)
    src, cached = CL.get_source(f, S, ds, ent, bb, seed)
    gamma = 1.0 / max(L, 64); C = raw['va_new'].shape[1]
    Nc = min(len(raw['va_new']) - CL.WIN + 1, N_MAX); nb = (Nc + CL.B - 1) // CL.B
    base = raw['va_new'][:Nc + CL.WIN - 1].clone()
    t_on = 8 * CL.B if nb >= 16 else max(1, nb // 3) * CL.B
    p_on = t_on + CL.WIN - 1                                         # 第 t_on 个窗口的末点起受影响；之前的窗口完全不受影响
    sw, sl = src.sig[:, 0].cpu().float(), src.sig[:, 1].cpu().float()
    rng = np.random.RandomState(2000 + seed)
    ivs = [(b * CL.B, b * CL.B + 32) for b in (10, 13, 16, 19, 22, 25) if b * CL.B + 32 + CL.WIN <= Nc]
    if len(ivs) < 3:                                                  # 验证段较短：在起点之后等距放 6 个
        ivs = [(int(x), int(x) + 32) for x in np.linspace(t_on + CL.B, Nc - 64, 6)]
    chs = [rng.choice(C, max(1, C // 2), replace=False) for _ in ivs]
    perms = [[rng.permutation(32) for _ in ch] for ch in chs]

    def lvl(x):
        x = x.clone(); x[p_on:] += LEVEL * sw[None]; return x

    def amp(x):
        # 围绕局部水平（64 点居中滑动均值）放大局部波动：窗口水平基本不变，只改变振幅
        # 12-13 在 GECCO×MLP 试跑后两处修正（均为场景构造的有效性，不涉及模型）：
        #  ① 初版围绕迁移段全局均值放大，会把窗口水平相对全局均值的偏差一并放大，不是纯振幅迁移；
        #  ② 初版强度 e^{2σ_ℓ} 因 σ_ℓ 受 S_MIN 下限影响可达 0.3–1.8，对应 1.9–35 倍放大，不现实；改为统一 ×2
        x = x.clone(); k = 64
        pad = torch.cat([x[:1].expand(k // 2, -1), x, x[-1:].expand(k // 2, -1)])
        m = pad.unfold(0, k, 1).mean(-1)[:len(x)]
        x[p_on:] = m[p_on:] + AMP_RATIO * (x[p_on:] - m[p_on:]); return x

    def struct(x):
        x = x.clone()
        for (a, b), ch, pm in zip(ivs, chs, perms):
            for c, p in zip(ch, pm):
                x[a:b, c] = x[a:b, c][torch.from_numpy(p)]
        return x
    # 窗口标签：有效尾（new 下标 i … i+WIN−1）与被扰动区间相交；L=100 时输入上下文相交而有效尾不相交的窗口为"模糊"
    lab = np.zeros(Nc, int); amb = np.zeros(Nc, bool)
    for a, b in ivs:
        i = np.arange(Nc); tail_hit = (i + CL.WIN - 1 >= a) & (i < b)
        in_hit = (i + CL.WIN - 1 >= a) & (i - (L - CL.WIN) < b)
        lab |= tail_hit; amb |= in_hit & ~tail_hit
    scen = dict(S0=base, S1=lvl(base), S2=amp(base), S3=lvl(amp(base)), S4=struct(base), S5=lvl(struct(base)))
    naive_B = (torch.tensor([1.0, 0, 0, 0], dtype=torch.float64, device=CL.DEV)[None].expand(C, 4).contiguous(),
               torch.tensor([0, 1.0, 0, 0], dtype=torch.float64, device=CL.DEV)[None].expand(C, 4).contiguous())
    runs = [(sc, 'L1') for sc in scen] + [(sc, 'L0') for sc in scen] + [(sc, 'L1naive') for sc in ('S0', 'S1', 'S3', 'S5')]
    out = dict(ds=ds, entity=ent, backbone=bb, seed=seed, L=L, gamma=gamma, n_windows=Nc, n_batches=nb, t_on=t_on, intervals=ivs,
               n_struct_windows=int(lab.sum()), source_cached=cached, source_diag=src.diag)
    traj = {}
    chk = dict(n_batches=0, F_decrease_max=0.0, resp_sum_err=0.0, nonfinite=0, s_clip=0)
    res = {}
    for sc, var in runs:
        model = CL.Model(src, 'L1', *naive_B) if var == 'L1naive' else CL.Model(src, var)
        st = build(raw, L, scen[sc]); rec = {k: [] for k in ('S', 'S_noR', 'R', 'pnA', 'pnA_frac', 'post_nA', 'pD', 'dL', 'dA', 'd', 's', 'cooc', 't_score', 't_infer', 'clip')}
        d = torch.zeros(C, dtype=torch.float64, device=CL.DEV); s = torch.zeros_like(d)
        Sw, d, s = CL.run_stream(f, model, st, d, s, gamma, rec, chk)
        dtr = torch.stack(rec['d']).numpy(); strj = torch.stack(rec['s']).numpy(); pD = torch.stack(rec['pD']).numpy()
        bon = t_on // CL.B
        s_raw = strj * sl.numpy()[None]
        r = dict(d_end=float(dtr[-4:].mean()), s_end=float(strj[-4:].mean()), s_end_ratio=float(s_raw[-4:].mean() / np.log(AMP_RATIO)), d_traj=dtr.mean(1).tolist(), s_traj=strj.mean(1).tolist(),
                 pD_after=pD[bon:].mean((0, 1)).tolist(), pD_before=pD[:bon].mean((0, 1)).tolist(),
                 S_batch=[float(Sw[i:i + CL.B].mean()) for i in range(0, Nc, CL.B)], s_clip=int(sum(rec['clip'])))
        ok = ~amb
        r['struct_auroc'] = auroc(Sw[ok], lab[ok])
        pf = torch.cat(rec['pnA_frac']).numpy()
        r['pnA_frac_struct'] = float(pf[lab.astype(bool) & ok].mean()) if lab.sum() else float('nan')
        r['pnA_frac_other'] = float(pf[~lab.astype(bool) & ok].mean())
        post = torch.cat(rec['post_nA']).numpy()
        r['post_struct'] = float(post[lab.astype(bool) & ok].mean()) if lab.sum() else float('nan'); r['post_other'] = float(post[~lab.astype(bool) & ok].mean())
        res[f'{sc}_{var}'] = r; traj[f'{sc}_{var}_S'] = Sw
    # 相对基线的评分响应：起点后第一批、最后 4 批的平均分数比
    for k, r in res.items():
        sc, var = k.split('_', 1); b0 = res[f'S0_{var}']['S_batch'] if f'S0_{var}' in res else None
        if b0 is not None:
            bon = t_on // CL.B; Sb = r['S_batch']
            r['S_ratio_onset'] = float(Sb[bon] / max(b0[bon], 1e-12)); r['S_ratio_late'] = float(np.mean(Sb[-4:]) / max(np.mean(b0[-4:]), 1e-12))
    out['results'] = res; out['checks'] = dict(chk, backbone_unchanged=CL.wsum(f) == ws0)
    od = f'{CL.OUT}/controlled/{ds}/{bb}/seed{seed}'; os.makedirs(od, exist_ok=True)
    json.dump(out, open(f'{od}/{ent}.json', 'w')); np.savez_compressed(f'{od}/{ent}.npz', labels=lab, ambiguous=amb, **traj)
    print(json.dumps({k: {kk: (round(v, 3) if isinstance(v, float) else None) for kk, v in r.items() if kk in ('d_end', 's_end_ratio', 'struct_auroc', 'S_ratio_onset', 'S_ratio_late')} for k, r in res.items()}, ensure_ascii=False))
    print(json.dumps(out['checks']))
