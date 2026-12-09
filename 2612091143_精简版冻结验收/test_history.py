"""冻结验收：振幅见证历史片段的单元测试（B5_8_leanfix，直接调用版本代码，不改版本代码）。

  python test_history.py
取值 = 时间索引的递增序列：训练 0..799，验证 800..999；测试段两种情形：
  连续：测试 1000..1599（紧接验证）；  不连续：测试 5000..5599（另一段记录）。
窗口按数据管线 load_entity 的同样方式构造（窗口长 10；窗口长 100 时验证 / 测试窗口带 90 点上下文，取自前一段末尾）。
按 calibrate() / score() 的代码路径重放：_begin_stream → 每批 _witness（截获片段）→ _push。逐片段检查：
  A 片段 64 点连续递增；B 片段以窗口自身末点结尾；C 不连续情形下片段不含测试段之前的任何点；
  D 被排除（预热期）的窗口数；E 每段流第一个参与统计的片段。"""
import importlib, sys
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/baselines/A1/B5_8_leanfix')
M = importlib.import_module('bcore.method')
D = importlib.import_module('bcore.data')
SEG, WIN, B = M.SEG, D.WIN, 256


def build(L, test0):
    t = lambda a, b: torch.arange(a, b, dtype=torch.float32)[:, None].numpy()
    tr, va, te = t(0, 800), t(800, 1000), t(test0, test0 + 600)
    if L == WIN:
        return D.windows(tr), D.windows(va), D.windows(te)
    import numpy as np
    ctx = L - WIN
    return (D.windows(tr, L), D.windows(np.concatenate([tr[-ctx:], va]), L),
            D.windows(np.concatenate([np.concatenate([tr, va])[-ctx:], te]), L))


def run(L, contiguous):
    test0 = 1000 if contiguous else 5000
    train, val, test = build(L, test0)
    cap = []
    M.log_amplitude = lambda X: (cap.append(X[:, :, 0].clone()), torch.zeros(X.shape[0], X.shape[2]))[1]
    m = M.B58.__new__(M.B58); m.device = torch.device('cpu'); m.n_var = 1; m.test_contiguous = contiguous
    m.v_lo, m.v_hi = torch.full((1,), -1e9), torch.full((1,), 1e9); m.vadm_lo = m.vadm_hi = None
    tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
    out = {}
    for name, stream, prev in (('验证流', val, tr_pts), ('测试流', test, None)):
        if name == '验证流':
            m._begin_stream(prev)
        else:
            m._begin_stream(hist_after_val if contiguous else None)
        segs, lasts = [], []
        for i in range(0, len(stream), B):
            xb = stream[i:i + B]; n0 = len(cap)
            m._witness(xb); m._push(xb)
            S = cap[-1]; k = len(xb) - len(S)                          # 被排除的窗口是本批最前面的 k 个
            segs.append(S); lasts.append(xb[k:, -1, 0])
        if name == '验证流':
            hist_after_val = m.hist.clone()
        S, last = torch.cat(segs), torch.cat(lasts)
        start = 800 if name == '验证流' else test0
        A = bool(((S[:, 1:] - S[:, :-1]) == 1).all())
        Bok = bool((S[:, -1] == last).all())
        C = bool((S >= start).all()) if (name == '测试流' and not contiguous) else None
        out[name] = dict(n_windows=len(stream), excluded=len(stream) - len(S), A=A, B=Bok, C=C,
                         first=(int(S[0, 0]), int(S[0, -1])), first_window_last=int(stream[0, -1, 0]))
    return out


ok = True
for L in (10, 100):
    for contiguous in (True, False):
        r = run(L, contiguous)
        print(f'== 窗口长 {L}，测试段{"连续（测试 1000..）" if contiguous else "不连续（测试 5000..）"}')
        for name, v in r.items():
            print(f'  {name}：{v["n_windows"]} 个窗口，预热期排除 {v["excluded"]} 个；第一个窗口末点 {v["first_window_last"]}，'
                  f'第一个参与统计的片段 {v["first"][0]}..{v["first"][1]}；A 片段连续={v["A"]}  B 以自身末点结尾={v["B"]}'
                  + (f'  C 不含测试段之前的点={v["C"]}' if v['C'] is not None else ''))
            ok &= v['A'] and v['B'] and (v['C'] is not False)
print('全部检查通过' if ok else '有检查未通过')
sys.exit(0 if ok else 1)
