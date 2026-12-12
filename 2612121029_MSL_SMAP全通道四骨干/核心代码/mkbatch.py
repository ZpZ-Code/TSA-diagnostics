"""生成 MSL/SMAP 逐通道 MLP 批次：python mkbatch.py <批名> <种子,...> [通道过滤 DS:CH,...]
命令照抄 12-11 bpfull 中成功的 P-15 MLP 任务，只换通道与种子。已跑的 P-15、T-3 跳过。"""
import os, sys
T = '/data/datasets/zpz/warehouse/TSA'; D = f'{T}/data/03_Public'; PY = f'{T}/.venv/bin/python'
EXT = f'{T}/诊断/2612112244_MSL补充/msl_ext.py'; DONE = {('MSL', 'P-15'), ('SMAP', 'T-3')}
SKIP = {('MSL', 'T-9'), ('SMAP', 'D-12')}   # 训练段不足两批 256 窗 / 验证段不足 64 点：B5_14 源域标定无法进行，所有方法一律剔除
name, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]
only = set(tuple(x.split(':')) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else None
L = []
for ds in ('MSL', 'SMAP'):
    for ch in sorted(p[:-6] for p in os.listdir(f'{D}/{ds}') if p.endswith('_train')):
        if (ds, ch) in DONE or (ds, ch) in SKIP or (only and (ds, ch) not in only):
            continue
        for s in seeds:
            env = f'env BENCH_TUNED={T}/benchmark/code/tuned.json {PY}'
            a = f'--ds {ds} --entity {ch} --backbone MLP --seed {s}'
            L.append(f'2000 {name}_{ds}_{ch}_MLP_s{s} {T}/benchmark/code {env} run_entity.py {a} && {env} run_tafas.py {a} '
                     f'&& cd {T}/baselines/A1/B5_19_evid && {PY} {EXT} export.py {a}')
open(f'{T}/诊断/{os.path.basename(os.path.dirname(os.path.abspath(__file__)))}/{name}.txt', 'w').write('\n'.join(L) + '\n')
print(len(L), 'jobs')
