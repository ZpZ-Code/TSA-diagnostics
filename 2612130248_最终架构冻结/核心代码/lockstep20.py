"""最终实现验收（一）：B5_14_arch 与 B5_20_k1b 同进程、同一骨干对象、同一批数据锁步运行，逐批比较。
  python lockstep20.py <ds> <entity> <骨干> [--seed 0] [--det 1]      （TimesNet 用 strict_tn.py 包装）
--det 1：torch.use_deterministic_algorithms(True, warn_only=True)、cuDNN 确定性、CUBLAS_WORKSPACE_CONFIG=:4096:8；
         实际触发的"无确定性实现"告警记入输出（与 Step 12 equiv_lockstep.py 相同的做法）。
必须逐位相同（适应轨迹不变）：标定的全部源域参照与 z；每批振幅观测（逐窗口局部对数振幅、整批均值、整批判决 a、打分区间）、
  R、dl²、三种授权（follow / admit / learn）、相依残差；每批更新后的跟随器 m / sd / prev / inn、动态振幅区间、历史缓冲、offset、
  保序流 θ / β、Adam 矩、prev_auth。
允许不同：评分授权 ã 与分数。另用独立的 numpy 实现（timemem19 Auth.stream 'K1b' 分支的同一公式）从 B5_20 的观测与锚点重算 ã，
  要求与 B5_20 在线 ã 逐位相同（验证流与测试流），并核对 S = R + (1 − ã)·dl²。
输出一行 JSON（同时写 lockstep/<任务>.json）。"""
import argparse, importlib.util, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device', default='cuda'); ap.add_argument('--det', type=int, default=1)
args = ap.parse_args()
if args.det:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import warnings      # noqa: E402
import numpy as np   # noqa: E402
import torch         # noqa: E402
WARN = set()
warnings.showwarning = lambda msg, *a, **k: WARN.add(str(msg).split(' does not have')[0][:120])

T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{T}/baselines/A1/B5_14_arch')
import core.model as M14                                # noqa: E402
from core.config import B                               # noqa: E402
from core.ops import batch_level                        # noqa: E402


def load_pkg(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{path}/__init__.py', submodule_search_locations=[path])
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


load_pkg('core20', f'{T}/baselines/A1/B5_20_k1b/core')
import core20.model as M20                              # noqa: E402
import core20.data as PD                                # noqa: E402  （B5_20 数据入口；公开五集与 B5_14 逐行相同，另含 MSL/SMAP）
from core20.backbones import build_backbone, INPUT_WIN  # noqa: E402


class Cmp:
    def __init__(self):
        self.r = {}

    def __call__(self, name, a, b, step):
        d = self._d(a, b)
        r = self.r.setdefault(name, dict(max=0.0, n_diff=0, first=None))
        if d is None or d > 0:
            r['n_diff'] += 1; r['first'] = step if r['first'] is None else r['first']
        r['max'] = float('inf') if d is None else max(r['max'], d)

    def _d(self, a, b):
        if a is None or b is None:
            return 0.0 if a is None and b is None else None
        if isinstance(a, (list, tuple)):
            if len(a) != len(b):
                return None
            ds = [self._d(x, y) for x, y in zip(a, b)]
            return None if any(x is None for x in ds) else max(ds, default=0.0)
        if isinstance(a, (int, float, bool)):
            return float(abs(float(a) - float(b)))
        a, b = torch.as_tensor(a).detach().cpu(), torch.as_tensor(b).detach().cpu()
        if a.shape != b.shape:
            return None
        if a.dtype == torch.bool:
            return float((a != b).sum())
        a, b = a.double(), b.double()
        same = (a == b) | (torch.isnan(a) & torch.isnan(b))
        return 0.0 if bool(same.all()) else float((a - b).abs()[~same].nan_to_num(float('inf')).max())


def k1b_ref(obs, A, fallback, n):
    """独立 numpy 实现（timemem19 Auth.stream：flo = L_lo − max(v_lo − vlo, 0)，fhi = L_hi + max(vhi − v_hi, 0)；NaN 窗口沿用回退）"""
    amp = np.full((n, obs.amps.shape[1]), np.nan); amp[obs.n_excl:] = obs.amps.double().cpu().numpy()
    vlo, vhi = obs.vlo.double().cpu().numpy(), obs.vhi.double().cpu().numpy()
    v_lo, v_hi = A.v_lo.double().cpu().numpy(), A.v_hi.double().cpu().numpy()
    flo = A.amp_lo.double().cpu().numpy() - np.maximum(v_lo - vlo, 0); fhi = A.amp_hi.double().cpu().numpy() + np.maximum(vhi - v_hi, 0)
    a0 = np.broadcast_to(fallback.cpu().numpy(), amp.shape)
    return np.where(np.isnan(amp), a0, ((amp >= flo) & (amp <= fhi)).astype(float))


def adam_state(opt, p):
    s = opt.state.get(p, {})
    return [s[k] for k in ('exp_avg', 'exp_avg_sq', 'step')] if s else None


def main():
    if args.det:
        torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device); ds, ent, bb, seed = args.ds, args.entity, args.backbone, args.seed
    torch.manual_seed(seed); np.random.seed(seed)
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, seed, PD.NVAR[ds], PD.WIN, dev)
    cont = PD.test_continues_train(ds, ent)
    m14 = M14.ArchTTA(f, PD.NVAR[ds], dev, test_contiguous=cont)
    m20 = M20.ArchTTA(f, PD.NVAR[ds], dev, test_contiguous=cont); m20.record = True
    t0 = time.time()
    torch.manual_seed(seed); v14 = m14.calibrate(D['val'], D['train'])
    torch.manual_seed(seed); v20 = m20.calibrate(D['val'], D['train'])
    C = Cmp(); A14, A20 = m14.anchor, m20.anchor; s14, s20 = m14.state, m20.state
    for k in ('tr_tail', 'flow_lo', 'flow_hi', 'dep_tau', 'v_lo', 'v_hi', 'lo_b', 'hi_b', 'sd0', 'm0', 'auth_train_tail', 'z'):
        C(f'标定/{k}', getattr(A14, k), getattr(A20, k), -1)
    for k in ('ref', 'keep', 'P', 'd'):
        C(f'标定/copula.{k}', getattr(A14.copula, k), getattr(A20.copula, k), -1)
    # 验证流：从验证段原始点（历史接训练段尾部，与 calibrate 相同）独立重算局部振幅，再用独立 numpy 公式重算 ã，与在线记录的验证 ã 比较
    from core20.ops import stream_points, segments, log_amplitude
    from core20.config import SEG
    nv = len(D['val'])
    va_only = stream_points(D['val'])[-(nv + PD.WIN - 1):].float().to(dev)    # 验证段自身的逐点序列（输入窗 100 的骨干要去掉训练段上下文）
    va_pts = torch.cat([A20.tr_tail.to(dev), va_only])
    ends = torch.arange(len(va_pts), device=dev)[-nv:]
    amp_v = log_amplitude(segments(va_pts, ends))                       # 验证窗口 i 的片段（历史接训练段尾部，与 calibrate 相同）
    va_rec = m20.val_rec; vi = 0; mism_val = 0; nval = 0
    for r in va_rec:
        n = r['a'].shape[0]
        class O:
            pass
        o = O(); o.amps = amp_v[vi:vi + n]; o.n_excl = 0; o.vlo = r['vlo']; o.vhi = r['vhi']
        ref = k1b_ref(o, A20, A20.auth_train_tail, n)
        mism_val += int((ref != r['a'].numpy()).sum()); nval += ref.size; vi += n
    C('验证/K1b在线vs独立重算(不一致单元数)', torch.tensor(float(mism_val)), torch.tensor(0.0), -1)

    def cmp_state(step):
        C('状态/跟随器m', s14.follower.m, s20.follower.m, step); C('状态/跟随器sd', s14.follower.sd, s20.follower.sd, step)
        C('状态/跟随器prev', s14.follower.prev, s20.follower.prev, step); C('状态/跟随器inn', s14.follower.inn, s20.follower.inn, step)
        C('状态/动态振幅区间lo', s14.vadm_lo, s20.vadm_lo, step); C('状态/动态振幅区间hi', s14.vadm_hi, s20.vadm_hi, step)
        C('状态/历史缓冲hist', s14.hist, s20.hist, step); C('状态/lead', int(s14.lead), int(s20.lead), step)
        C('状态/offset', s14.offset, s20.offset, step)
        C('状态/保序流θ', s14.flow.theta.detach(), s20.flow.theta.detach(), step); C('状态/保序流β', s14.flow.beta.detach(), s20.flow.beta.detach(), step)
        for nm, p, q in (('θ', s14.flow.theta, s20.flow.theta), ('β', s14.flow.beta, s20.flow.beta)):
            C(f'状态/Adam({nm})', adam_state(s14.opt, p), adam_state(s20.opt, q), step)
        C('状态/prev_auth', s14.prev_auth, s20.prev_auth, step); C('状态/批计数t', s14.t, s20.t, step)
    cmp_state(-1)

    Xt = D['test']; nb = (len(Xt) + B - 1) // B
    S14, S20 = [], []; mism = 0; ntot = 0; flip = 0; recon = 0.0
    for b in range(nb):
        x = Xt[b * B:(b + 1) * B].to(dev); n = x.shape[0]
        fb = s20.prev_auth
        o14, o20 = m14.observe(x), m20.observe(x)
        for k in ('amps', 'vm', 'a', 'vlo', 'vhi', 'hist'):
            C(f'观测/{k}', getattr(o14, k), getattr(o20, k), b)
        C('观测/n_excl', o14.n_excl, o20.n_excl, b)
        p14, p20 = m14.score(x, o14), m20.score(x, o20)
        C('评分/R', p14.R, p20.R, b); C('评分/dl2', p14.dl2, p20.dl2, b)
        ref = k1b_ref(o20, A20, fb, n)
        mism += int((ref != p20.a_s.cpu().numpy()).sum()); ntot += ref.size
        flip += int((p14.a_s != p20.a_s).sum())
        recon = max(recon, float((p20.R + (1 - p20.a_s) * p20.dl2 - p20.S).abs().max()))
        a14, a20 = m14.authorise(x, o14), m20.authorise(x, o20)
        for k in ('follow', 'admit', 'learn', 'dep_residual'):
            C(f'授权/{k}', getattr(a14, k), getattr(a20, k), b)
        m14.update(x, o14, a14); m20.update(x, o20, a20)
        cmp_state(b)
        S14.append(p14.S.mean(1).cpu()); S20.append(p20.S.mean(1).cpu())
    same = {k: v for k, v in C.r.items() if v['n_diff'] == 0}
    diff = {k: v for k, v in C.r.items() if v['n_diff'] > 0}
    out = dict(ds=ds, entity=ent, backbone=bb, seed=seed, det=args.det, sec=round(time.time() - t0, 1), n_batches=nb,
               n_items=len(C.r), n_items_identical=len(same), items_differ=diff,
               K1b_online_vs_independent_test=mism, K1b_units_test=ntot, K1b_online_vs_independent_val=mism_val, K1b_units_val=nval,
               score_recon_maxabs=recon, auth_flip_vs_G2_frac=flip / max(1, ntot), nondeterministic_ops=sorted(WARN))
    os.makedirs(f'{HERE}/lockstep', exist_ok=True)
    json.dump(out, open(f'{HERE}/lockstep/{ds}_{ent}_{bb}_s{seed}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
