"""在线时序审计的最小单元测试：用"取值 = 时间索引"的人工递增序列，展示 B5_7 振幅见证实际读取的时间点。

  python test_segments.py [版本目录 ...]      默认比较 B5_7_lean（原版）与 B5_7_segfix（只修正片段索引）
直接调用版本代码中的 B57._witness，用一个只记录输入的 log_amplitude 替身截获片段，不改版本代码。
构造：上一批最后 63 个窗口的末点 = 946..1008（即 hist），当前批 256 个窗口，窗口 i 覆盖时间点 1000+i .. 1009+i，
末点 1009+i。于是：
  窗口 i 自身的历史    = 时间点 <= 1009+i
  当前批可用信息      = 时间点 <= 1264（当前批最后一个窗口的末点）
  下一批的未来信息    = 时间点 >= 1265
预期（文档"以窗口最后一个点结尾的 64 点片段"）：窗口 i 的片段 = 946+i .. 1009+i。"""
import importlib, os, sys
import torch

ROOT = '/data/datasets/zpz/warehouse/TSA/baselines/A1'
VERSIONS = sys.argv[1:] or ['B5_7_lean', 'B5_7_segfix']


def load(ver):
    for k in [k for k in sys.modules if k == 'bcore' or k.startswith('bcore.')]:
        del sys.modules[k]
    sys.path.insert(0, f'{ROOT}/{ver}')
    try:
        return importlib.import_module('bcore.method')
    finally:
        sys.path.pop(0)


def describe(seg, i):
    s = seg.tolist()
    own_last = 1009 + i
    contiguous = all(b - a == 1 for a, b in zip(s, s[1:]))
    beyond_own = [t for t in s if t > own_last]
    next_batch = [t for t in s if t >= 1265]
    return (f'窗口 {i:3d}：读取 {s[0]:.0f}, {s[1]:.0f}, …, {s[-2]:.0f}, {s[-1]:.0f}（共 {len(s)} 点）  预期 {946 + i}..{own_last}  '
            f'连续={contiguous}  含自身末点={own_last in s}  超出自身末点={[int(t) for t in beyond_own]}  含下一批={len(next_batch) > 0}')


def main():
    C, Bn = 2, 256
    t = torch.arange(1300, dtype=torch.float32)
    series = t[:, None].repeat(1, C)                                   # 每个通道的取值都等于时间索引
    x = torch.stack([series[1000 + i: 1010 + i] for i in range(Bn)])   # 当前批：窗口 i = 时间点 1000+i .. 1009+i
    ok = True
    for ver in VERSIONS:
        M = load(ver)
        captured = {}

        def fake_log_amplitude(X):
            captured['X'] = X.clone()
            return torch.zeros(X.shape[0], X.shape[2])

        M.log_amplitude = fake_log_amplitude
        m = M.B57.__new__(M.B57)                                        # 只需要 _witness 用到的属性
        m.device = torch.device('cpu')
        m.hist = series[946:1009]                                      # 上一批最后 63 个窗口的末点
        m.v_lo, m.v_hi = torch.full((C,), -1e9), torch.full((C,), 1e9)
        m.vadm_lo = m.vadm_hi = None
        m._witness(x)
        segs = captured['X'][:, :, 0]                                  # (256, 64)，取通道 0
        print(f'== {ver}：片段张量形状 {tuple(captured["X"].shape)}')
        for i in (0, 1, 2, 255):
            print('  ' + describe(segs[i], i))
        expected = torch.stack([t[946 + i: 1010 + i] for i in range(Bn)])
        match = bool(torch.equal(segs, expected))
        print(f'  全部 256 个片段与预期一致：{match}')
        ok &= match if ver.endswith('segfix') else True
    # _push 之后的 hist：应为当前批最后 63 个窗口的末点 1202..1264
    M = load(VERSIONS[0]); m = M.B57.__new__(M.B57); m.hist = series[946:1009]
    m._push(x)
    print(f'== _push 后的 hist：{m.hist[0, 0]:.0f}..{m.hist[-1, 0]:.0f}（{len(m.hist)} 点；预期 1202..1264）')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
