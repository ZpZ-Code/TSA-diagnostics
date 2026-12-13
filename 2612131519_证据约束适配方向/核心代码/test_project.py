"""投影闭式解的单元测试：python test_project.py
与 scipy SLSQP 数值解比较（随机、零梯度、同向共线、反向共线、d0 已可行、投影为零等情况）。"""
import sys, numpy as np, torch
from scipy.optimize import minimize
sys.argv = ['x', 'GECCO', 'GECCO', 'MLP', '--mode', 'A2']
import importlib.util
spec = importlib.util.spec_from_file_location('ev', __file__.replace('test_project.py', 'run_evdir.py')); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
rng = np.random.default_rng(0); worst = 0; n = 0; bad = []; worse = 0


def ref(d0, g, h):
    cons = [{'type': 'ineq', 'fun': lambda d: -g @ d}, {'type': 'ineq', 'fun': lambda d: h @ d}]
    r = minimize(lambda d: 0.5 * np.sum((d - d0) ** 2), d0, jac=lambda d: d - d0, constraints=cons, method='SLSQP', options=dict(ftol=1e-14, maxiter=500))
    return r.x


cases = []
for _ in range(400):
    k = int(rng.integers(2, 40)); d0, g, h = rng.normal(size=(3, k))
    cases.append((d0, g, h))
k = 10
for _ in range(50):
    d0, g = rng.normal(size=(2, k)); c = rng.uniform(0.1, 3)
    cases += [(d0, g, c * g), (d0, g, -c * g), (d0, np.zeros(k), g), (d0, g, np.zeros(k)), (-np.abs(d0) * np.sign(g), g, -g * 0)]
for d0, g, h in cases:
    d, act = ev.project(torch.tensor(d0, dtype=torch.float64), torch.tensor(g, dtype=torch.float64), torch.tensor(h, dtype=torch.float64))
    d = d.numpy(); r = ref(d0, g, h)
    assert g @ d <= 1e-9 * (np.linalg.norm(g) * np.linalg.norm(d) + 1) and h @ d >= -1e-9 * (np.linalg.norm(h) * np.linalg.norm(d) + 1), act
    err = np.linalg.norm(d - r) / max(np.linalg.norm(d0), 1e-12); n += 1
    rfeas = (g @ r <= 1e-9 * (np.linalg.norm(g) * np.linalg.norm(r) + 1)) and (h @ r >= -1e-9 * (np.linalg.norm(h) * np.linalg.norm(r) + 1))
    if err > 1e-6:
        dd, dr = np.linalg.norm(d - d0), np.linalg.norm(r - d0)
        bad.append((err, act, dd, dr, rfeas))
        if rfeas and dr < dd - 1e-9 * max(dd, 1e-12):
            worse += 1                                      # 闭式解比可行的数值解离 d0 更远 = 闭式解错
    worst = max(worst, err)
print(f'{n} 个情况全部可行；与 SLSQP 解的最大相对差 {worst:.2e}；差 > 1e-6 的 {len(bad)} 个，其中闭式解比可行数值解更远（即错误）的 {worse} 个')
for b_ in sorted(bad, reverse=True)[:5]:
    print('  相对差 %.2e 主动集 %s  ‖d*−d0‖ %.6g  ‖SLSQP−d0‖ %.6g  SLSQP 可行 %s' % b_)
