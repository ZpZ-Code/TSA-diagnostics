"""在线时序审计：score / 交叉授权 / 跟随器 / 保序流的实际执行顺序。

  python test_order.py [版本目录]      默认 B5_7_lean
在合成数据上用替身骨干（无参数，输出 0.9·输入）跑真实的 calibrate → 测试流前 3 批的 score → adapt，
包装各方法记录事件，并给每个状态打版本号：跟随器 m 每次 update 后版本 +1，流参数每走一步版本 +1，
offset 每次 _set_offset 后版本 +1，振幅区间每次扩宽后版本 +1。打印每一批打分时读到的各状态版本，以及适应时写入的顺序。"""
import importlib, sys
import torch
import torch.nn as nn

ROOT = '/data/datasets/zpz/warehouse/TSA/baselines/A1'
VER = sys.argv[1] if len(sys.argv) > 1 else 'B5_7_lean'
sys.path.insert(0, f'{ROOT}/{VER}')
M = importlib.import_module('bcore.method')
D = importlib.import_module('bcore.data')

torch.manual_seed(0)
T, C = 6000, 3
base = torch.cumsum(0.05 * torch.randn(T, C), 0) + torch.sin(torch.arange(T)[:, None] / 20.0)
train, val, test = D.windows(base[:3000].numpy()), D.windows(base[3000:4000].numpy()), D.windows(base[4000:].numpy())


class Dummy(nn.Module):
    tail = 0

    def forward(self, y):
        return 0.9 * y


ver = dict(m=0, flow=0, offset=0, vadm=0, hist=0)
log = []
Fol = M.Follower
_upd = Fol.update


def upd(self, level, a):
    _upd(self, level, a)
    if getattr(self, '_tracked', False):
        ver['m'] += 1; log.append(f'    跟随器更新：m 版本 → {ver["m"]}（用当前批的批水平与当前批的判决 a）')


Fol.update = upd
m = M.B57(Dummy(), C, torch.device('cpu'))
m.calibrate(val, train, log=lambda *_: None)
m.F._tracked = True
for name in ('_witness', '_evidence', '_recon', '_admit', '_set_offset', '_push'):
    orig = getattr(m, name)

    def wrap(*a, _o=orig, _n=name):
        if _n == '_witness':
            log.append(f'    振幅见证：读 hist 版本 {ver["hist"]}（上一批末点）+ 当前批全部窗口末点；振幅区间版本 {ver["vadm"]}')
        if _n == '_evidence':
            log.append(f'    水平证据：用跟随器 m 版本 {ver["m"]}、sd（同一版本）、当前批的判决 a')
        if _n == '_recon':
            log.append(f'    骨干误差：用 offset 版本 {ver["offset"]}、流参数版本 {ver["flow"]}')
        r = _o(*a)
        if _n == '_admit':
            ver['vadm'] += 1; log.append(f'    交叉授权：用当前批的批水平与 m 版本 {ver["m"]} 判断是否在带内，扩宽振幅区间 → 版本 {ver["vadm"]}')
        if _n == '_set_offset':
            ver['offset'] += 1; log.append(f'    更新 offset → 版本 {ver["offset"]}（由刚更新的 m 计算）')
        if _n == '_push':
            ver['hist'] += 1; log.append(f'    hist 追加当前批末点 → 版本 {ver["hist"]}')
        return r
    setattr(m, name, wrap)
_step = m.flow_opt.step


def step(*a, **k):
    r = _step(*a, **k); ver['flow'] += 1
    log.append(f'    保序流 Adam 一步 → 版本 {ver["flow"]}（损失在 offset 版本 {ver["offset"]} 下计算，即下一批打分所用的坐标系；权重来自当前批原始数据的相依见证）')
    return r


m.flow_opt.step = step
for b in range(3):
    x = test[b * 256:(b + 1) * 256]
    log.append(f'== 测试第 {b} 批：score')
    m.score(x)
    log.append(f'== 测试第 {b} 批：adapt')
    m.adapt(x)
print('\n'.join(log))
