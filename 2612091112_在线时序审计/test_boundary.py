"""在线时序审计：标定阶段与流的起点。用数据管线自己的 windows()（窗口长 10、步长 1）把"取值 = 时间索引"的序列切成
训练 / 验证 / 测试窗口，按 B5_7 calibrate() 与 score() 的代码路径重放片段索引（直接调用版本代码的 _segs 与 _push）。

  python test_boundary.py [版本目录]      默认 B5_7_lean
时间轴：训练 0..799，验证 800..999（训练段最后 20%，与训练连续），测试 1000..1599（另一段记录，这里为演示仍接着编号）。"""
import importlib, sys
import torch

ROOT = '/data/datasets/zpz/warehouse/TSA/baselines/A1'
VER = sys.argv[1] if len(sys.argv) > 1 else 'B5_7_lean'
sys.path.insert(0, f'{ROOT}/{VER}')
M = importlib.import_module('bcore.method')
D = importlib.import_module('bcore.data')

t = torch.arange(1600, dtype=torch.float32)[:, None]
train, val, test = D.windows(t[:800].numpy()), D.windows(t[800:1000].numpy()), D.windows(t[1000:].numpy())
m = M.B57.__new__(M.B57); m.device = torch.device('cpu')
SEG = M.SEG

# 1) 标定：训练、验证的片段由逐点序列切出（calibrate 第 145、154–156 行）
tr_pts = torch.cat([train[0, :-1], train[:, -1]]).float()
va_pts = torch.cat([val[0, :-1], val[:, -1]]).float()
seg_tr = m._segs(tr_pts, torch.arange(SEG - 1, len(tr_pts)))
seg_va = m._segs(va_pts, torch.arange(SEG - 1, len(va_pts)))
print(f'标定 训练：逐点序列 {tr_pts[0, 0]:.0f}..{tr_pts[-1, 0]:.0f}（{len(tr_pts)} 点，连续={bool((tr_pts[1:] - tr_pts[:-1] == 1).all())}）；'
      f'第一个片段 {seg_tr[0, 0, 0]:.0f}..{seg_tr[0, -1, 0]:.0f}，最后一个 {seg_tr[-1, 0, 0]:.0f}..{seg_tr[-1, -1, 0]:.0f}')
print(f'标定 验证：逐点序列 {va_pts[0, 0]:.0f}..{va_pts[-1, 0]:.0f}；第一个片段 {seg_va[0, 0, 0]:.0f}..{seg_va[0, -1, 0]:.0f}'
      f'——片段以给定点结尾（含该点），无负索引；验证段前 63 个点没有片段（统计量只从第 64 个点起）')

# 2) 流：验证流从训练末尾 63 点起（第 167 行），每批只追加各窗口的末点（第 113、135 行）
hist = tr_pts[-(SEG - 1):]
pts = torch.cat([hist, val[:256, -1]])
print(f'验证流第一批：hist = {hist[0, 0]:.0f}..{hist[-1, 0]:.0f}，追加的窗口末点从 {val[0, -1, 0]:.0f} 起'
      f'——时间点 {800}..{int(val[0, -1, 0]) - 1} 从未进入片段序列（缺 {int(val[0, -1, 0]) - 800} 点）')
m.hist = tr_pts[-(SEG - 1):].clone()
for i in range(0, len(val), 256):
    m._push(val[i:i + 256])
print(f'验证流结束后 hist = {m.hist[0, 0]:.0f}..{m.hist[-1, 0]:.0f}；测试第一批追加的窗口末点从 {test[0, -1, 0]:.0f} 起'
      f'——时间点 1000..{int(test[0, -1, 0]) - 1} 从未进入片段序列（缺 {int(test[0, -1, 0]) - 1000} 点；只在测试第一个窗口内部出现）')
