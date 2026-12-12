"""生成 MSL/SMAP 逐通道全量批次（TimesNet、PatchTST、iTransformer；MLP 已由 chmlp 批跑）：python mkfull.py <批名> <种子,...> [DS:CH,...]
命令照抄 12-11 bpfull 中成功的 P-15 任务，只换通道与种子；TimesNet 末尾去掉检查点里的优化器状态（strip_optim.py --force）。
通道剔除（四个骨干共用一组通道）：训练集 < 764 点（B5_14 源域标定需要训练段至少两批 256 个 100 点窗口）。"""
import os, sys
import pandas as pd
T = '/data/datasets/zpz/warehouse/TSA'; D = f'{T}/data/03_Public'; PY = f'{T}/.venv/bin/python'; HERE = os.path.dirname(os.path.abspath(__file__))
EXT = f'{T}/诊断/2612112244_MSL补充/msl_ext.py'; DONE = {('MSL', 'P-15'), ('SMAP', 'T-3')}; MINTR = 764
name, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]
only = set(tuple(x.split(':')) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else None
TN, TS = [], []
for ds in ('MSL', 'SMAP'):
    for ch in sorted(p[:-6] for p in os.listdir(f'{D}/{ds}') if p.endswith('_train')):
        if (ds, ch) in DONE or (only and (ds, ch) not in only):
            continue
        if len(pd.read_parquet(f'{D}/{ds}/{ch}_train/labels.parquet')) < MINTR:
            continue
        for s in seeds:
            env = f'env BENCH_TUNED={T}/benchmark/code/tuned.json {PY}'
            senv = f'env BENCH_RES={T}/results/strict_tn BENCH_OUT={T}/results/strict_tn BENCH_TUNED={T}/benchmark/code/tuned.json {PY}'
            a = f'--ds {ds} --entity {ch} --backbone TIMESNET --seed {s}'
            TN.append(f'13000 {name}_{ds}_{ch}_TIMESNET_s{s} {T}/benchmark/code {env} run_entity.py {a} && {env} run_tafas.py {a} '
                      f'&& cd {T}/baselines/A1/B5_19_evid && {PY} {T}/benchmark/code/strict_tn.py {T}/baselines/_shared/third_party/CANDI_backbone {EXT} export.py {a} '
                      f'&& cd {T}/benchmark/code && {senv} strict_tn.py {T}/benchmark/code/CANDI run_entity.py {a} && {senv} strict_tn.py {T}/benchmark/code/CANDI run_tafas.py {a} '
                      f'&& {PY} {HERE}/strip_optim.py --force --procs 1 --one {T}/results/_backbones/{ds}/TIMESNET/seed{s}/{ch}/checkpoint_best.pth')
            for bb in ('PATCHTST', 'ITRANSFORMER'):
                b = f'--ds {ds} --entity {ch} --backbone {bb} --seed {s}'
                TS.append(f'4000 {name}_{ds}_{ch}_{bb}_s{s} {T}/benchmark/code {env} run_tslib_tta.py --backbone {bb} --ds {ds} --entity {ch} --seed {s} '
                          f'&& cd {T}/baselines/A1/B5_19_evid && {PY} {EXT} export.py {b}')
open(f'{HERE}/{name}.txt', 'w').write('\n'.join(TN + TS) + '\n')
print(len(TN), 'TimesNet +', len(TS), 'PatchTST/iTransformer jobs')
