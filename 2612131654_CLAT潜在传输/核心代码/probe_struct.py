"""第 7 节失败分析（另有 spike：+5σ_w 局部私有偏离，检验私有后验对明显可见的局部异常是否响应）（只读诊断）：局部结构扰动（S4）在四维观测中是否可见，私有后验在被扰动的通道上是否响应。
python probe_struct.py <ds> <实体> <骨干>：恒等传输状态下，对 S4 与 S0 的同一批窗口计算 u 与逐通道 S_ic，
比较"有效尾被扰动的（窗口, 通道）"与同通道未扰动单元：标准化观测各维的变化（S4 − S0）中位数、逐通道 S 的 AUROC、P(A≠0) 均值。"""
import sys, json
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import clat as CL, controlled as CT

ds, ent, bb = sys.argv[1:4]; KIND = sys.argv[4] if len(sys.argv) > 4 else "shuffle"   # shuffle = S4 打乱顺序；spike = 同一区间、同一组通道上 +5σ_w 局部偏离（只读诊断）
D, f, S, raw, L = CL.setup(ds, ent, bb, 0); src, _ = CL.get_source(f, S, ds, ent, bb, 0); model = CL.Model(src, 'L1')
C = raw['va_new'].shape[1]; Nc = min(len(raw['va_new']) - CL.WIN + 1, CT.N_MAX); base = raw['va_new'][:Nc + CL.WIN - 1].clone()
nb = (Nc + CL.B - 1) // CL.B; t_on = 8 * CL.B if nb >= 16 else max(1, nb // 3) * CL.B
rng = np.random.RandomState(2000)
ivs = [(b * CL.B, b * CL.B + 32) for b in (10, 13, 16, 19, 22, 25) if b * CL.B + 32 + CL.WIN <= Nc]
if len(ivs) < 3:
    ivs = [(int(x), int(x) + 32) for x in np.linspace(t_on + CL.B, Nc - 64, 6)]
chs = [rng.choice(C, max(1, C // 2), replace=False) for _ in ivs]; perms = [[rng.permutation(32) for _ in ch] for ch in chs]
pert = base.clone(); lab = np.zeros((Nc, C), bool)
for (a, b), ch, pm in zip(ivs, chs, perms):
    for c, p in zip(ch, pm):
        if KIND == 'spike':
            pert[a:b, c] += 5.0 * float(src.sig[c, 0])
        else:
            pert[a:b, c] = pert[a:b, c][torch.from_numpy(p)]
    i = np.arange(Nc); hit = (i + CL.WIN - 1 >= a) & (i < b); lab[np.ix_(hit, ch)] = True
z = torch.zeros(C, dtype=torch.float64, device=CL.DEV)
U = {}
for nm, x in (('S0', base), ('S4', pert)):
    st = CL.Stream(raw['va_ctx'], raw['tr_pts'], x, L)
    y = CL.raw_features(f, st.win, st.sd, z, z); u, miss = src.std(y)
    U[nm] = (u.cpu().numpy(), model.score(u, miss).cpu().numpy())
du = U['S4'][0] - U['S0'][0]
win_hit = lab.any(1)
out = dict(ds=ds, backbone=bb, kind=KIND, n_units_perturbed=int(lab.sum()),
           du_median_perturbed={n: float(np.median(np.abs(du[lab][:, i]))) for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])},
           u_abs_median_normal={n: float(np.median(np.abs(U['S0'][0][~lab][:, i]))) for i, n in enumerate(['w', 'ℓ', 'q̄', 'r_c'])},
           channel_auroc_S=float(roc_auc_score(lab[win_hit | True].ravel(), U['S4'][1].ravel())),
           pnA_perturbed=float((1 - np.exp(-U['S4'][1][lab])).mean()), pnA_other=float((1 - np.exp(-U['S4'][1][~lab])).mean()),
           window_auroc_channel_mean=float(roc_auc_score(win_hit, U['S4'][1].mean(1))),
           frac_channels_perturbed_in_hit_windows=float(lab[win_hit].mean()))
print(json.dumps(out, ensure_ascii=False))
