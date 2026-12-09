"""任务一：实际依赖与算法版本核验。按 run_cau.py 的方式导入 cau，打印实际加载的模块文件、MD5，并与 B5_8 的 FROZEN_md5.txt、
诊断文件夹中的核心代码副本比对；逐行比较 PolicyB58.calibrate / adapt 与 B5_8 原方法的差异；列出版本目录之外的运行依赖。

  python audit_deps.py           （CPU 即可，不跑任何任务）"""
import difflib, hashlib, inspect, os, sys, textwrap

T = '/data/datasets/zpz/warehouse/TSA'
CAU_DIR = f'{T}/baselines/A1/B5_9_cau'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.path.insert(0, CAU_DIR)            # 与 run_cau.py 相同：脚本目录在 sys.path[0]
os.chdir(CAU_DIR)                      # 与调度时的工作目录相同
import cau as C                        # noqa: E402

md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
print('== 1. 实际加载的模块')
mods = ['cau', 'decouple', 'run', 'bcore', 'bcore.method', 'bcore.data', 'bcore.backbones', 'bcore.flow']
for k in mods:
    m = sys.modules.get(k)
    f = getattr(m, '__file__', None)
    print(f'{k:16s} {f}  md5={md5(f) if f else "-"}')
print('cau.DC is decouple:', C.DC is sys.modules['decouple'], ' cau.M is bcore.method:', C.M is sys.modules['bcore.method'])
print('decouple.VER_DIR =', C.DC.VER_DIR)

print('\n== 2. B5_8 运行文件 vs FROZEN_md5.txt vs 诊断副本')
V = f'{T}/baselines/A1/B5_8_leanfix'
frozen = dict(l.split()[::-1] for l in open(f'{V}/FROZEN_md5.txt') if l.strip() and not l.startswith('#'))
copies = [d for d in sorted(os.listdir(f'{T}/诊断')) if os.path.isdir(f'{T}/诊断/{d}/核心代码/B5_8_leanfix')]
for rel, h in sorted(frozen.items()):
    live = md5(f'{V}/{rel}')
    cp = {d[:10]: md5(f'{T}/诊断/{d}/核心代码/B5_8_leanfix/{rel[2:]}') == live for d in copies}
    print(f'{rel:24s} frozen={h} live={live} 一致={h == live}  诊断副本一致={all(cp.values())}')
loaded = {os.path.relpath(sys.modules[k].__file__, V) for k in ('run', 'bcore.method', 'bcore.data', 'bcore.backbones', 'bcore.flow')}
print('实际加载的 B5_8 文件都在冻结清单内:', all(('./' + r) in frozen for r in loaded), sorted(loaded))
for f in ('cau.py', 'run_cau.py'):
    print(f'B5_9_cau/{f} md5={md5(f"{CAU_DIR}/{f}")}  诊断副本一致={md5(f"{CAU_DIR}/{f}") == md5(f"{T}/诊断/2612091742_反事实适应效用/核心代码/B5_9_cau/{f}")}')
print(f'decouple.py md5={md5(C.DC.__file__)}')

print('\n== 3. 运行时对 B5_8 的改写（猴子补丁 / 覆盖）')
print('M.log_amplitude 被替换为截获版:', C.M.log_amplitude is C.DC._cap_log_amplitude, '（只截获输出，数值原样返回）')
print('CAU 的方法解析顺序:', [c.__name__ for c in C.CAU.__mro__])
for name in ('calibrate', 'adapt', '_witness', '_evidence', '_recon', 'score'):
    owner = next(c for c in C.CAU.__mro__ if name in c.__dict__)
    print(f'  {name:10s} 由 {owner.__module__}.{owner.__name__} 提供')


def body(f):
    return [l.rstrip() for l in textwrap.dedent(inspect.getsource(f)).splitlines() if l.strip() and not l.strip().startswith('#')]


print('\n== 4. PolicyB58.calibrate / adapt 与 B5_8 原方法的逐行差异（忽略注释与空行）')
for name in ('calibrate', 'adapt'):
    a, b = body(getattr(C.M.B58, name)), body(getattr(C.PolicyB58, name))
    d = [l for l in difflib.unified_diff(a, b, 'B58.' + name, 'PolicyB58.' + name, n=0, lineterm='') if not l.startswith(('---', '+++', '@@'))]
    print(f'-- {name}：{len(d)} 行差异'); print('\n'.join(d))

print('\n== 5. 版本目录之外的运行依赖（不在 B5_8 / B5_9 版本内）')
B = sys.modules['bcore.backbones']
ext = [C.DC.__file__, f'{B.TSL_CODE}/tslib_bb.py', f'{B.TP}/CANDI_backbone/models/mlp/modeling_mlp.py',
       f'{B.TP}/CANDI_backbone/models/timesnet/modeling_timesnet.py', f'{B.TP}/CANDI_backbone/config.py',
       f'{T}/baselines/Time-Series-Library/models/PatchTST.py', f'{T}/baselines/Time-Series-Library/models/iTransformer.py']
for p in ext:
    print(f'{p}  md5={md5(p) if os.path.isfile(p) else "缺失"}')
print('预训练骨干权重根目录:', B.ROOT, '（环境变量 BCODE_BACKBONES 可改）；数据根目录:', sys.modules['bcore.data'].DATA)
