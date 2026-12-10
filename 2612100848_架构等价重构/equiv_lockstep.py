"""Step 12 等价性验收：重构实现（baselines/A1/B5_14_arch）与 B5_8+G2 原实现（B5_8_leanfix 冻结源码 + decouple.Scored mode=2）
在同一进程、同一骨干对象、同一批数据上锁步运行，逐批比较。

  python equiv_lockstep.py <ds> <entity> <骨干> [--device cuda|cpu] [--det 1]
  --det 1：torch.use_deterministic_algorithms(True, warn_only=True)、cuDNN 确定性、CUBLAS_WORKSPACE_CONFIG=:4096:8 —— 两边执行同一串运算，
           差异只能来自实现或输出中列出的、没有确定性实现的算子（CPU 上没有这类算子）；--det 0 时差异还包含 GPU 非确定性。

逐批比较（每项记录：全程最大绝对差、出现差异的批数、首个差异批号）：
  标定    保序流定义域、CDF 参照、通道筛选、精度矩阵、相依阈值、振幅区间、水平范围、sd0、z、训练尾部授权、验证窗口分数（逐通道）、标定后的状态
  见证    振幅：逐窗口对数振幅、整批均值、整批判决 a、区间；G2 评分授权 ã；水平：带内掩码、dl²；相依：窗口残差、学习权重
  评分    R、逐通道分数、窗口分数
  状态    跟随器 m / sd / prev / inn、动态振幅区间、历史缓冲、offset、保序流 θ / β、Adam 一阶 / 二阶矩与步数、学习比例日志、prev_auth
G2 前缀因果性（只在重构实现上，选 3 个批 × 6 个截断位置）：把窗口 i 末点之后的所有原始点换成 3x+5，重新切窗口后打分，
  比较窗口 0..i 的分数是否逐位不变；同时给出整批判决 G0（ã = a）在同样扰动下前缀分数的变化作为灵敏度对照。
输出 results/A1/B5_14_arch/equiv/<任务>.pt（含双方测试 / 验证分数）与一行 JSON 摘要。"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('ds'); ap.add_argument('entity'); ap.add_argument('backbone')
ap.add_argument('--device', default='cuda'); ap.add_argument('--det', type=int, default=1)
ap.add_argument('--threads', type=int, default=4)
args = ap.parse_args()
if args.det:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import warnings      # noqa: E402
import numpy as np   # noqa: E402
import torch         # noqa: E402
WARN = set()
warnings.showwarning = lambda msg, *a, **k: WARN.add(str(msg).split(' does not have')[0][:120])

T = '/data/datasets/zpz/warehouse/TSA'
sys.path.insert(0, f'{T}/baselines/A1/B5_13_dualwit')
import decouple as DC                                   # noqa: E402  原实现：B5_8_leanfix 冻结源码 + G2（mode=2）
sys.path.insert(0, f'{T}/baselines/A1/B5_14_arch')
from core import data as PD                             # noqa: E402
from core.backbones import build_backbone, INPUT_WIN    # noqa: E402
from core.model import ArchTTA                          # noqa: E402
from core.ops import batch_level, stream_points         # noqa: E402
from core.config import B                               # noqa: E402

OUT = f'{T}/results/A1/B5_14_arch/equiv'


class Cmp:
    def __init__(self):
        self.d = {}

    def __call__(self, name, a, b, step):
        if a is None or b is None:
            diff = 0.0 if (a is None and b is None) else float('inf')
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                diff = float('inf')
            else:
                diff = max([0.0] + [float((torch.as_tensor(x).double().cpu() - torch.as_tensor(y).double().cpu()).abs().max()) for x, y in zip(a, b)])
        else:
            a, b = torch.as_tensor(a).cpu(), torch.as_tensor(b).cpu()
            if a.shape != b.shape:
                diff = float('inf')
            elif a.numel() == 0:
                diff = 0.0
            else:
                diff = float((a.double() - b.double()).abs().max())
                if not np.isfinite(diff):     # 两边同位置都是 inf/nan 视为相同
                    diff = 0.0 if torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.where(a.isnan(), 0, a), torch.where(b.isnan(), 0, b)) else float('inf')
        e = self.d.setdefault(name, dict(max_abs=0.0, n_diff=0, first=None, n=0))
        e['n'] += 1
        e['max_abs'] = max(e['max_abs'], diff)
        if diff != 0:
            e['n_diff'] += 1
            if e['first'] is None:
                e['first'] = step


def adam_state(opt, p):
    s = opt.state.get(p, {})
    return [s[k] for k in ('exp_avg', 'exp_avg_sq', 'step')] if s else None


def main():
    torch.set_num_threads(args.threads)
    if args.det:
        # warn_only：CUDA 上 median（带索引）等没有确定性实现的算子照常运行并告警；实际触发的告警记入输出，用来区分实现差异与 GPU 非确定性
        torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device)
    ds, ent, bb = args.ds, args.entity, args.backbone
    torch.manual_seed(0); np.random.seed(0)
    D = PD.load_entity(ds, ent, INPUT_WIN[bb])
    f = build_backbone(bb, ds, ent, 0, PD.NVAR[ds], PD.WIN, dev)
    cont = PD.test_continues_train(ds, ent)
    ref = DC.Scored(f, PD.NVAR[ds], dev, 0, key=f'{ds}_{ent}', test_contiguous=cont, mode=2, record=True)
    new = ArchTTA(f, PD.NVAR[ds], dev, test_contiguous=cont)
    t0 = time.time()
    torch.manual_seed(0); val_ref = ref.calibrate(D['val'], D['train'], log=lambda *_: None)
    torch.manual_seed(0); val_new = new.calibrate(D['val'], D['train'])
    C = Cmp(); A, st = new.anchor, new.state
    # ---- 标定 ----
    for name, a, b in (('标定/保序流定义域lo', ref.flow.lo, st.flow.lo), ('标定/保序流段宽w', ref.flow.w, st.flow.w),
                       ('标定/CDF参照', ref.cw.ref, A.copula.ref), ('标定/通道筛选keep', ref.cw.keep, A.copula.keep),
                       ('标定/精度矩阵P', ref.cw.P, A.copula.P), ('标定/相依阈值τ', ref.cw_tau_w, A.dep_tau),
                       ('标定/振幅区间v_lo', ref.v_lo, A.v_lo), ('标定/振幅区间v_hi', ref.v_hi, A.v_hi),
                       ('标定/水平范围lo_b', ref.lo_b, A.lo_b), ('标定/水平范围hi_b', ref.hi_b, A.hi_b),
                       ('标定/sd0', ref.F.sd0, A.sd0), ('标定/z', ref.z, A.z),
                       ('标定/训练尾部授权', ref.rec['val'][0]['prev'], A.auth_train_tail),
                       ('标定/验证窗口分数', val_ref, val_new), ('标定/验证逐通道分数', ref.val_ch, new.val_ch)):
        C(name, a, b, -1)
    n_val = len(ref.rec['val'])                 # 验证流的 G2 评分授权由"验证逐通道分数"逐位比较覆盖
    ref.rec['val'] = []

    def cmp_state(step):
        F = ref.F
        C('状态/跟随器m', F.m, st.follower.m, step); C('状态/跟随器sd', F.sd, st.follower.sd, step)
        C('状态/跟随器prev', F.prev, st.follower.prev, step); C('状态/跟随器inn', F.inn, st.follower.inn, step)
        C('状态/动态振幅区间lo', ref.vadm_lo, st.vadm_lo, step); C('状态/动态振幅区间hi', ref.vadm_hi, st.vadm_hi, step)
        C('状态/历史缓冲hist', ref.hist, st.hist, step); C('状态/lead', int(ref._lead), int(st.lead), step)
        C('状态/offset', ref.offset, st.offset, step)
        C('状态/保序流θ', ref.flow.theta.detach(), st.flow.theta.detach(), step); C('状态/保序流β', ref.flow.beta.detach(), st.flow.beta.detach(), step)
        for nm, p, q in (('θ', ref.flow.theta, st.flow.theta), ('β', ref.flow.beta, st.flow.beta)):
            C(f'状态/Adam({nm})', adam_state(ref.flow_opt, p), adam_state(st.opt, q), step)
        C('状态/prev_auth', ref._prev_a, st.prev_auth, step)
        C('状态/批计数t', ref.t, st.t, step); C('状态/学习比例日志', ref.log['learn_frac'], st.log['learn_frac'], step)
    cmp_state(-1)

    Xt = D['test']; nb = (len(Xt) + B - 1) // B
    full = [b for b in range(nb) if min(B, len(Xt) - b * B) == B]
    probe_batches = sorted(set([full[0], full[len(full) // 2], full[-1]])) if full else []
    cuts = [0, 1, 31, 127, 200, 254]
    s_ref, s_new, caus = [], [], []
    for b in range(nb):
        x = Xt[b * B:(b + 1) * B].to(dev); n = x.shape[0]
        # ---- 原实现：打分 → 读授权（只读）→ 适应 ----
        sr = ref.score(x); rb = ref.rec['test'][-1]
        a_s_ref = DC.g2_authorisation(rb['amps'], rb['n_excl'], rb['vlo'], rb['vhi'], rb['prev'], n)
        inside_ref = (DC.M.batch_level(x) - ref.F.m).abs() <= ref.z * ref.F.sd
        cr_ref = ref.cw.residual(x); wgt_ref = (cr_ref.mean(1, keepdim=True) <= ref.cw_tau_w).float().expand(-1, cr_ref.shape[1])
        sch_ref, w_ref = ref._sch.clone(), ref._w
        ref.adapt(x)
        # ---- 重构实现：observe → score → authorise → update ----
        obs = new.observe(x); parts = new.score(x, obs)
        if b in probe_batches:                                   # G2 前缀因果性（score 只读，可重复调用）
            # 基准与扰动版用同一种方式由逐点序列切窗口（内存布局相同，排除求和顺序带来的末位差）
            pts = stream_points(x).contiguous(); L = x.shape[1]
            xb = pts.unfold(0, L, 1).permute(0, 2, 1)
            assert torch.equal(xb, x)
            ob = new.observe(xb); pb = new.score(xb, ob)
            for i in cuts:
                if i >= n - 1:
                    continue
                p2 = pts.clone(); p2[i + L:] = 3 * pts[i + L:] + 5
                x2 = p2.unfold(0, L, 1).permute(0, 2, 1)
                assert torch.equal(x2[:i + 1], xb[:i + 1])
                o2 = new.observe(x2); q2 = new.score(x2, o2)
                g0 = pb.R + (1 - ob.a) * pb.dl2; g0b = q2.R + (1 - o2.a) * q2.dl2
                caus.append(dict(批=b, 截断i=i, G2前缀分数最大差=float((q2.S[:i + 1] - pb.S[:i + 1]).abs().max()),
                                 G2前缀评分授权翻转=int((q2.a_s[:i + 1] != pb.a_s[:i + 1]).sum()),
                                 R前缀最大差=float((q2.R[:i + 1] - pb.R[:i + 1]).abs().max()),
                                 G2后缀分数变化=float((q2.S[i + 1:] - pb.S[i + 1:]).abs().max()),
                                 G0前缀评分授权翻转=int((o2.a != ob.a).sum()) * (i + 1),
                                 G0前缀分数最大差=float((g0b[:i + 1] - g0[:i + 1]).abs().max()),
                                 G0整批判决翻转通道数=int((o2.a != ob.a).sum())))
            C('因果/基准切窗与原批分数', pb.S, parts.S, b)
            o3 = new.observe(x); p3 = new.score(x, o3)               # 重复调用：observe / score 不写状态
            C('纯度/重复observe+score', p3.S, parts.S, b)
        auth = new.authorise(x, obs)
        new.update(x, obs, auth)
        # ---- 逐批比较 ----
        C('见证/振幅 逐窗口对数振幅', rb['amps'], obs.amps, b); C('见证/振幅 无完整历史窗口数', rb['n_excl'], obs.n_excl, b)
        C('见证/振幅 整批均值vm', w_ref['vm'], obs.vm, b); C('见证/振幅 区间lo', rb['vlo'], obs.vlo, b); C('见证/振幅 区间hi', rb['vhi'], obs.vhi, b)
        C('授权/振幅→跟随器 a', w_ref['a'], auth.follow, b); C('授权/G2评分授权 ã', a_s_ref, parts.a_s, b)
        C('授权/水平→振幅区间扩展', inside_ref, auth.admit, b); C('见证/水平 dl²', rb['dl2'], parts.dl2, b)
        C('见证/相依 窗口残差', cr_ref, auth.dep_residual, b); C('授权/相依→保序流学习权重', wgt_ref, auth.learn, b)
        C('评分/R', rb['r'], parts.R, b); C('评分/逐通道分数', sch_ref, parts.S, b); C('评分/窗口分数', sr, parts.S.mean(1), b)
        cmp_state(b)
        s_ref.append(sr.cpu()); s_new.append(parts.S.mean(1).cpu())
        ref.rec['test'] = []; ref.rec['traj'] = []
    s_ref, s_new = torch.cat(s_ref).numpy(), torch.cat(s_new).numpy()
    sec = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    tag = f'{ds}_{ent}_{bb}_{dev.type}' + ('' if args.det else '_nondet')
    out = dict(task=tag, det=args.det, device=str(dev), seconds=sec, n_batches=nb, n_val_batches=n_val, cmp=C.d, causality=caus, nondet_ops=sorted(WARN),
               test_ref=s_ref, test_new=s_new, val_ref=val_ref, val_new=val_new, labels=D['test_labels'])
    torch.save(out, f'{OUT}/{tag}.pt.tmp'); os.replace(f'{OUT}/{tag}.pt.tmp', f'{OUT}/{tag}.pt')
    bad = {k: v for k, v in C.d.items() if v['max_abs'] != 0 and not k.startswith('因果/')}
    cz = dict(G2前缀分数最大差=max([c['G2前缀分数最大差'] for c in caus], default=0.0), G2前缀授权翻转=sum(c['G2前缀评分授权翻转'] for c in caus),
              G0前缀授权翻转=sum(c['G0前缀评分授权翻转'] for c in caus), 布局差=C.d.get('因果/基准切窗与原批分数', {}).get('max_abs'),
              G0前缀分数最大差=max([c['G0前缀分数最大差'] for c in caus], default=0.0))
    print(json.dumps(dict(task=tag, sec=round(sec), 逐项全同=not bad, 有差异项={k: [v['max_abs'], v['n_diff'], v['first']] for k, v in bad.items()},
                          窗口分数完全相同=bool(np.array_equal(s_ref, s_new)), 因果=cz, 非确定性算子=sorted(WARN)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
