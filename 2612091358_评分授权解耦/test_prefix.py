"""评分授权解耦的单元测试（合成数据，替身骨干，CPU）。

  python test_prefix.py
1 前缀不变性：第 k-1 批开头一段噪声并水平上移（该批被拒，跟随器不跟），第 k 批振幅正常但带有水平偏离；两条测试流在第 k 批
  第 i 个窗口的末点（含）之前完全相同，之后不同（第二条在该点之后加入大幅噪声，使整批振幅判决翻转）。
  检查第 k 批窗口 0..i 的分数：G1、G2 两条流逐值相同；G0 不同（整批判决用到了后续窗口）。
2 状态轨迹：同一数据分别以 G0、G1、G2 在线运行，逐批比较跟随器 m、sd、offset、保序流参数、振幅区间、hist，以及骨干误差 r，
  要求逐值相同（评分授权不进入任何适应）。
3 离线组合：由 G0 运行导出的分量离线组合出的 G1、G2 验证 / 测试分数，与 G1、G2 在线运行的分数逐值相同。"""
import sys
import torch
import torch.nn as nn

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/诊断/2612091358_评分授权解耦')
import decouple as DC   # noqa: E402

D = DC.R.PD
torch.manual_seed(0)
T, C = 6000, 3
base = torch.cumsum(0.05 * torch.randn(T, C), 0) + torch.sin(torch.arange(T)[:, None] / 20.0)
K, I = 2, 100                                         # 第 K 批的第 I 个窗口
TEST0 = 4000                                          # 测试段起点
P = TEST0 + K * 256 + I + D.WIN - 1                   # 该窗口的末点（时间索引）
S1 = TEST0 + (K - 1) * 256                            # 第 K-1 批起点
gb = torch.Generator().manual_seed(2)
base[S1:S1 + 150] += 2.0 * torch.randn(150, C, generator=gb)   # 第 K-1 批开头一段噪声：该批振幅判决为拒绝，跟随器不跟
base[S1:] += 5.0                                      # 同时水平上移：第 K 批的窗口相对跟随器水平有偏离（dl>0）
# 噪声在第 K 批第一个片段（起点 S1+202）之前结束，所以第 K 批自身振幅正常，原始流的整批判决为放行（豁免）


class Dummy(nn.Module):
    tail = 0

    def forward(self, y):
        return 0.9 * y


def run(series, mode, contiguous=True):
    tr, va, te = D.windows(series[:3000].numpy()), D.windows(series[3000:TEST0].numpy()), D.windows(series[TEST0:].numpy())
    m = DC.Scored(Dummy(), C, torch.device('cpu'), 0, test_contiguous=contiguous, mode=mode)
    val = m.calibrate(va, tr, log=lambda *_: None)
    s = []
    for i in range(0, len(te), 256):
        x = te[i:i + 256]; s.append(m.score(x)); m.adapt(x)
    return torch.cat(s), torch.as_tensor(val), m


ok = True
alt = base.clone(); g = torch.Generator().manual_seed(1)
alt[P + 1:] += 3.0 * torch.randn(T - P - 1, C, generator=g)          # 只改该窗口末点之后的数据
lo, hi = K * 256, K * 256 + I + 1
print(f'== 1 前缀不变性：第 {K} 批（测试窗口 {lo}..{lo + 255}），固定窗口 {lo}..{hi - 1}（末点 ≤ 时间 {P}），改变时间 {P + 1} 之后的数据')
for mode in (0, 1, 2):
    s1, _, _ = run(base, mode); s2, _, _ = run(alt, mode)
    same = bool(torch.equal(s1[lo:hi], s2[lo:hi]))
    print(f'  G{mode}：窗口 {lo}..{hi - 1} 的分数逐值相同 = {same}；最大差 {float((s1[lo:hi] - s2[lo:hi]).abs().max()):.3e}')
    ok &= same if mode in (1, 2) else True
for contiguous in (True, False):
    print(f'== 2 状态轨迹与骨干误差（测试段{"连续" if contiguous else "不连续：测试流从空历史开始"}）')
    runs = {mode: run(base, mode, contiguous) for mode in (0, 1, 2)}
    ref = runs[0][2].rec
    for mode in (1, 2):
        rec = runs[mode][2].rec
        same_traj = all(all((a[k] is None and b[k] is None) or torch.equal(a[k], b[k]) for k in a) for a, b in zip(ref['traj'], rec['traj']))
        same_r = all(torch.equal(a['r'], b['r']) and torch.equal(a['dl2'], b['dl2']) and torch.equal(a['a'], b['a'])
                     for ph in ('val', 'test') for a, b in zip(ref[ph], rec[ph]))
        print(f'  G{mode} vs G0：{len(rec["traj"])} 批的状态轨迹逐值相同 = {same_traj}；骨干误差 r、dl²、适应授权逐值相同 = {same_r}')
        ok &= same_traj and same_r
    print('== 3 离线组合 vs 在线')
    for mode in (0, 1, 2):
        v_off, t_off, _, _ = DC.recombine(ref, mode)
        t_on, v_on = runs[mode][0], runs[mode][1]
        dt = float((torch.as_tensor(t_off) - t_on).abs().max()); dv = float((torch.as_tensor(v_off) - v_on).abs().max())
        print(f'  G{mode}：测试分数最大差 {dt:.2e}，验证分数最大差 {dv:.2e}')
        ok &= dt < 1e-5 and dv < 1e-5
    if not contiguous:
        b0 = ref['test'][0]
        print(f'  不连续时测试第一批：预热期 {b0["n_excl"]} 个窗口（G2 在这些窗口上沿用验证流最后一批的授权）')
print('全部检查通过' if ok else '有检查未通过')
sys.exit(0 if ok else 1)
