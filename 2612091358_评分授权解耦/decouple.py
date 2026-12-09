"""评分授权解耦诊断（诊断/2612091358_评分授权解耦/）的共用代码：三种评分授权 G0/G1/G2 的在线实现、分量导出与离线组合。

只改变"评分授权"（水平证据是否豁免），不改变"适应授权"：跟随器、交叉授权、保序流、振幅区间、历史状态全部沿用
B5_8_leanfix 原样（adapt() 读的始终是整批判决 self._w['a']）。B5_8_leanfix 的源码不改，这里只做子类覆盖。

评分：S_c = r_c + (1 − ã_c) · dl_c²（B5_8 中 kl≡1）。r：骨干误差；dl：窗口水平超出正常带的距离；ã：评分授权。
  G0：ã = 当前批整批振幅统计的判决 a（= B5_8 原样；用到批内后续窗口）。
  G1：ã = 上一批的适应授权 a。
      - 测试流第一批：验证流最后一批的 a；
      - 验证流第一批：对训练段最后 256 个窗口的片段做同样的振幅判决（训练段与验证段连续，属于合法历史）。
  G2：窗口 i 的 ã = 当前批中截至窗口 i（含）已到达的有效片段的对数振幅均值，用同样的区间判决（区间 = 本批打分时有效的
      [v_lo, v_hi] ∪ 已扩宽部分，只由之前的批决定）。
      - 预热期（截至窗口 i 还没有有效片段，只发生在不连续测试流的第一批前 54 个窗口）沿用 G1 的授权（上一批 / 验证流最后一批）。
"""
import importlib, os, sys
import numpy as np
import torch

VER_DIR = '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_8_leanfix'
sys.path.insert(0, VER_DIR)
R = importlib.import_module('run')
M = importlib.import_module('bcore.method')
_orig_log_amplitude = M.log_amplitude
_cap = []


def _cap_log_amplitude(X):
    out = _orig_log_amplitude(X)
    _cap.append(out)
    return out


M.log_amplitude = _cap_log_amplitude             # 只截获输出，结果原样返回


def g2_authorisation(amps, n_excl, vlo, vhi, fallback, n_windows):
    """amps (n_valid, C)：本批第 n_excl.. 个窗口的对数振幅；-> (n_windows, C) 的逐窗口评分授权"""
    a = fallback[None].expand(n_windows, -1).clone()
    if len(amps):
        # float64 累加：被振幅下限截断的平坦通道上，每个窗口的对数振幅都恰为 log(S_MIN)，区间边界也常恰为该值；
        # float32 累加再相除在 CPU / GPU 上会差一个末位，使"等于边界"时的判决翻转。float64 下相同数值的前缀均值精确等于该值。
        cm = torch.cumsum(amps.double(), 0) / torch.arange(1, len(amps) + 1, device=amps.device, dtype=torch.float64)[:, None]
        a[n_excl:] = ((cm >= vlo.double()) & (cm <= vhi.double())).float()
    return a


class Scored(M.B58):
    """mode 0 / 1 / 2 = G0 / G1 / G2。record=True 时导出组合所需的全部分量与状态轨迹。"""

    def __init__(self, *a, mode=0, record=True, **k):
        super().__init__(*a, **k)
        self.mode, self.record = mode, record
        self._prev_a = None
        self.rec = dict(val=[], test=[], traj=[])
        self.phase = 'val'

    def calibrate(self, val, train, log=print):
        self._tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float().to(self.device)
        out = super().calibrate(val, train, log=log)
        _cap.clear()                                                         # 标定阶段整段的对数振幅，不需要
        self.phase = 'test'
        return out

    def _train_tail_auth(self):
        """G1 / G2 验证流第一批之前的合法授权：训练段最后 256 个窗口的片段做同样的振幅判决"""
        tr = self._tr_pts
        ends = torch.arange(len(tr) - 256, len(tr), device=self.device)
        vm = _orig_log_amplitude(self._segs(tr, ends)).mean(0)
        return ((vm >= self.v_lo) & (vm <= self.v_hi)).float()

    @torch.no_grad()
    def _witness(self, x):
        vlo, vhi = self.v_lo, self.v_hi
        if self.vadm_lo is not None:
            vlo, vhi = torch.minimum(vlo, self.vadm_lo), torch.maximum(vhi, self.vadm_hi)
        n0 = len(_cap)
        w = super()._witness(x)
        assert len(_cap) == n0 + 1
        amps = _cap.pop()
        w.update(amps=amps, n_excl=x.shape[0] - len(amps), vlo=vlo, vhi=vhi)
        return w

    def _recon(self, x):
        self._last_r = super()._recon(x)
        return self._last_r

    @torch.no_grad()
    def _evidence(self, x, w):
        base = super()._evidence(x, w)                                     # B5_8 原样（G0），同时得到 r
        r = self._last_r
        dl2 = torch.relu((M.window_level(x, self.tail) - self.F.m).abs() - self.z * self.F.sd) ** 2
        assert torch.allclose(base, r + (1 - w['a']) * dl2, rtol=1e-5, atol=1e-7), '分量重组与原分数不一致'
        if self._prev_a is None:                                           # 验证流第一批
            self._prev_a = self._train_tail_auth()
        if self.mode == 0:
            a_s = w['a'][None].expand(x.shape[0], -1)
        elif self.mode == 1:
            a_s = self._prev_a[None].expand(x.shape[0], -1)
        else:
            a_s = g2_authorisation(w['amps'], w['n_excl'], w['vlo'], w['vhi'], self._prev_a, x.shape[0])
        if self.record:
            self.rec[self.phase].append(dict(r=r.cpu(), dl2=dl2.cpu(), a=w['a'].cpu(), amps=w['amps'].cpu(), n_excl=int(w['n_excl']),
                                             vlo=w['vlo'].cpu(), vhi=w['vhi'].cpu(), prev=self._prev_a.cpu()))
        self._prev_a = w['a']                                              # 下一批用：本批的适应授权
        return base if self.mode == 0 else r + (1 - a_s) * dl2

    @torch.no_grad()
    def adapt(self, x):
        super().adapt(x)
        if self.record:
            self.rec['traj'].append(dict(m=self.F.m.cpu().clone(), sd=self.F.sd.cpu().clone(), offset=self.offset.cpu().clone(),
                                         theta=self.flow.theta.detach().cpu().clone(), beta=self.flow.beta.detach().cpu().clone(),
                                         vadm_lo=None if self.vadm_lo is None else self.vadm_lo.cpu().clone(),
                                         vadm_hi=None if self.vadm_hi is None else self.vadm_hi.cpu().clone(),
                                         hist=self.hist.cpu().clone()))


def run_task(ds, ent, bb, seed=0, mode=0, device=None, record=True):
    """与 B5_8_leanfix 的 run.run() 相同的流程。-> (测试窗口分数, 验证窗口分数, 窗口标签, 方法对象)"""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
    f = R.build_backbone(bb, ds, ent, seed, R.PD.NVAR[ds], R.PD.WIN, dev)
    m = Scored(f, R.PD.NVAR[ds], dev, seed, key=f'{ds}_{ent}', test_contiguous=R.PD.test_continues_train(ds, ent), mode=mode, record=record)
    val = m.calibrate(D['val'], D['train'], log=lambda *_: None)
    s = []
    for i in range(0, len(D['test']), R.B):
        x = D['test'][i:i + R.B].to(dev)
        s.append(m.score(x).cpu()); m.adapt(x)
    return torch.cat(s).numpy(), val, D['test_labels'], m


def recombine(rec, mode):
    """由导出分量离线组合：-> (验证窗口分数, 测试窗口分数, 测试逐窗口逐通道评分授权, 测试逐窗口逐通道水平证据项)"""
    out = {}
    for ph in ('val', 'test'):
        S, A, L = [], [], []
        for b in rec[ph]:
            n = b['r'].shape[0]
            if mode == 0:
                a_s = b['a'][None].expand(n, -1)
            elif mode == 1:
                a_s = b['prev'][None].expand(n, -1)
            else:
                a_s = g2_authorisation(b['amps'], b['n_excl'], b['vlo'], b['vhi'], b['prev'], n)
            lv = (1 - a_s) * b['dl2']
            S.append((b['r'] + lv).mean(1)); A.append(a_s); L.append(lv)
        out[ph] = (torch.cat(S).numpy(), torch.cat(A).numpy(), torch.cat(L).numpy())
    return out['val'][0], out['test'][0], out['test'][1], out['test'][2]
