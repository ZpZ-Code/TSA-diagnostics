"""Step 14 机制单元测试（CPU、4 线程、确定性）：python test_nca.py → 打印每项通过与否
T1 门控真值表与确认参照写入函数
T2 N0 与 B5_14 锁步输出逐位相同（SMD machine-1-1 × MLP）
T3 强制 h ≡ 1：N2、N1 与 N0 逐位相同（确认门总被 h 放行，退化为原版）
T4 强制 h ≡ 0：N2 的确认参照全程不变；每批 follow ⊆ a ∧ a*、admit ⊆ κ ∧ κ*；N1 全程不跟随、不扩展
T5 自然 h 的 N2：每段连续 h = 0 内确认参照不变；确认参照只在 h = 1 的批、只在被放行的通道、只写入当前批的量
T6 合成共同漂移（单通道，h ≡ 0）：奇数批水平不动、振幅 +0.1（水平见证放行扩展），偶数批振幅不动、水平 +0.8（已扩展区间放行跟随）；
   N0 的 m 与区间无界棘轮，N2 的可达范围被确认参照限制"""
import itertools, sys
import numpy as np
import torch

torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_16_nca')
import nca as N   # noqa: E402
from core.state import Follower   # noqa: E402

ok = lambda name, c: print(('通过 ' if c else '失败 ') + name, flush=True)

# T1
good = True
for a, k, as_, ks, h in itertools.product([False, True], repeat=5):
    f, d = N.nca_gate(torch.tensor([a]), torch.tensor([k]), torch.tensor([as_]), torch.tensor([ks]), h)
    good &= bool(f.item() == (a and (as_ or h))) and bool(d.item() == (k and (ks or h)))
ok('T1 门控真值表（32 种组合）', good)
ms, lo, hi = torch.tensor([0., 0.]), torch.tensor([0., 0.]), torch.tensor([1., 1.])
r0 = N.confirm_update(ms, lo, hi, torch.tensor([5., 5.]), torch.tensor([3., 3.]), torch.tensor([True, False]), torch.tensor([False, True]), False)
r1 = N.confirm_update(ms, lo, hi, torch.tensor([5., 5.]), torch.tensor([3., 3.]), torch.tensor([True, False]), torch.tensor([False, True]), True)
ok('T1 确认写入：h=0 不变，h=1 只写放行通道', all(torch.equal(x, y) for x, y in zip(r0, (ms, lo, hi))) and
   torch.equal(r1[0], torch.tensor([5., 0.])) and torch.equal(r1[1], lo) and torch.equal(r1[2], torch.tensor([1., 3.])))

T = ('SMD', 'machine-1-1', 'MLP')
run = lambda v, fh=None: N.run_task(*T, v, device='cpu', force_h=fh)
n0 = run('N0')
ref = torch.load('/data/datasets/zpz/warehouse/TSA/results/A1/B5_14_arch/equiv/SMD_machine-1-1_MLP_cpu.pt', weights_only=False)
ok('T2 N0 与 B5_14 逐位相同（测试 / 验证分数）', np.array_equal(n0['test'], ref['test_new']) and np.array_equal(n0['val'], ref['val_new']))
n2h1, n1h1 = run('N2', True), run('N1', True)
ok('T3 h≡1：N2 与 N0 逐位相同', np.array_equal(n2h1['test'], n0['test']) and torch.equal(n2h1['follow'], n0['follow']) and torch.equal(n2h1['admit'], n0['admit']))
ok('T3 h≡1：N1 与 N0 逐位相同', np.array_equal(n1h1['test'], n0['test']))
n2h0, n1h0 = run('N2', False), run('N1', False)
c1 = all(torch.equal(n2h0[k], n2h0[k][:1].expand_as(n2h0[k])) for k in ('m_star', 'vs_lo', 'vs_hi'))
c2 = bool((~n2h0['follow'] | (n2h0['a'] & n2h0['a_star'])).all()) and bool((~n2h0['admit'] | (n2h0['kappa'] & n2h0['kappa_star'])).all())
ok(f'T4 h≡0：N2 确认参照全程不变（{len(n2h0["m_star"])} 批）', c1)
ok('T4 h≡0：N2 每批 follow ⊆ a∧a*，admit ⊆ κ∧κ*', c2)
ok('T4 h≡0：N1 全程不跟随、不扩展', not bool(n1h0['follow'].any()) and not bool(n1h0['admit'].any()))
n2 = run('N2')
h = n2['h'].bool().numpy(); nb = len(h); good = True; ninv = 0
for b in range(nb - 1):
    nxt = (n2['m_star'][b + 1], n2['vs_lo'][b + 1], n2['vs_hi'][b + 1])
    exp = N.confirm_update(n2['m_star'][b], n2['vs_lo'][b], n2['vs_hi'][b], n2['level'][b], n2['vm'][b], n2['follow'][b], n2['admit'][b], bool(h[b]))
    good &= all(torch.equal(x, y) for x, y in zip(nxt, exp))
    if not h[b]:
        ninv += 1; good &= all(torch.equal(x, y) for x, y in zip(nxt, (n2['m_star'][b], n2['vs_lo'][b], n2['vs_hi'][b])))
        good &= bool((~n2['follow'][b] | n2['a_star'][b]).all()) and bool((~n2['admit'][b] | n2['kappa_star'][b]).all())
ok(f'T5 自然 h：{ninv} 个 h=0 批上确认参照不变、动作受确认参照约束；全部 {nb - 1} 次转移符合写入规则（h=1 比例 {h.mean():.3f}）', good)

# T6 合成共同漂移
z, sd0 = 2.0, 1.0
def sim(nca, B_=40):
    F = Follower(torch.tensor([0.]), torch.tensor([sd0])); lo, hi = torch.tensor([0.]), torch.tensor([1.])
    ms, slo, shi = torch.tensor([0.]), lo.clone(), hi.clone()
    for b in range(1, B_ + 1):
        lvl, vm = torch.tensor([0.8 * (b // 2)]), torch.tensor([1.0 + 0.1 * ((b + 1) // 2)])   # 交替：奇数批振幅 +0.1，偶数批水平 +0.8
        a = (vm >= lo) & (vm <= hi); k = (lvl - F.m).abs() <= z * F.sd
        if nca:
            f, d = N.nca_gate(a, k, (vm >= slo) & (vm <= shi), (lvl - ms).abs() <= z * sd0, False)
        else:
            f, d = a, k
        if d.any():
            lo, hi = torch.minimum(lo, vm), torch.maximum(hi, vm)
        F.update(lvl, f.float())
    return float(F.m), float(hi)
m0_, h0_ = sim(False); m2_, h2_ = sim(True)
print(f'    N0：m 终值 {m0_:.1f}，区间上界 {h0_:.2f}；N2：m 终值 {m2_:.1f}，区间上界 {h2_:.2f}；确认参照 m*=0、V*=[0,1]')
ok('T6 合成共同漂移：N0 棘轮（m、区间随批数线性增长），N2 的 m 不动、区间只扩到水平离开 m*±z·sd0 为止', m0_ >= 15 and h0_ >= 2.9 and m2_ == 0.0 and h2_ <= 1.0 + 0.1 * 3 + 1e-6)
