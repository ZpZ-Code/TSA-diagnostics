"""删除骨干检查点里的 Adam 优化器状态（用户 12-11 批准）：python strip_optim.py [--one PATH] [--procs N]
优化器状态只在训练保存时写入，评测、各 TTA 方法和我们的导出只读 model_state（CANDI trainer.load_best_model、B5_14 core/backbones.py）。
每个文件：去掉 optimizer_state 存到临时文件 → 读回逐张量 torch.equal 比对 model_state 与其余键 → 原子替换，保留原修改时间。
两小时内改过的文件跳过（可能是正在跑的任务）。结果追加到同目录 strip_optim.log。"""
import os, sys, glob, time
from multiprocessing import Pool
import torch

T = '/data/datasets/zpz/warehouse/TSA'; LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'strip_optim.log')


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def strip(p):
    st = os.stat(p)
    if time.time() - st.st_mtime < 7200 and not FORCE:
        return f'SKIP_RECENT {p}'
    ck = torch.load(p, map_location='cpu', mmap=True, weights_only=False)
    if not isinstance(ck, dict) or 'optimizer_state' not in ck:
        return f'SKIP_NOOPT {p}'
    new = {k: v for k, v in ck.items() if k != 'optimizer_state'}
    tmp = p + '.stripping'
    torch.save(new, tmp)
    back = torch.load(tmp, map_location='cpu', mmap=True, weights_only=False)
    if not same(new, back):
        os.remove(tmp); return f'FAIL_VERIFY {p}'
    os.replace(tmp, p); os.utime(p, (st.st_atime, st.st_mtime))
    return f'OK {st.st_size / 1e9:.3f}->{os.path.getsize(p) / 1e9:.3f} GB {p}'


FORCE = '--force' in sys.argv     # 任务末尾对刚训好的检查点调用时用

if __name__ == '__main__':
    if '--one' in sys.argv:
        files = [sys.argv[sys.argv.index('--one') + 1]]
    else:
        files = sorted(glob.glob(f'{T}/results/_backbones/**/checkpoint_best.pth', recursive=True))
    n = int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else 4
    with Pool(n) as pool, open(LOG, 'a') as f:
        for r in pool.imap_unordered(strip, files):
            f.write(r + '\n'); f.flush()
