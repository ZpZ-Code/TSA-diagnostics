"""核对 BCode 与冻结版 B5_5（baselines/A1/B5_5_rawwit）逐任务分数是否一致。

  python tools/verify.py [OUT_ROOT]      # 默认 BCode/out
对 OUT_ROOT 下每个任务，读冻结版同一任务（同数据集、实体、骨干、种子）的分数，报告相关系数、最大相对差、AUROC/AUPRC 差。"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = '/data/datasets/zpz/warehouse/TSA/results/A1/B5_5_rawwit'
TAG = 'lr_scale0.0_flow16_flow_auth2_cw_raw1'


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/out'
    worst = 1.0
    for f in sorted(glob.glob(f'{root}/*/*/seed*/*/alpha0.5/B5_5/result.json')):
        d = os.path.dirname(f); ds, bb, seed, ent = d.split(os.sep)[-6:-2]
        fz = f'{FROZEN}/{ds}/{bb}/{seed}/{ent}/alpha0.5/{TAG}'
        if not os.path.isfile(f'{fz}/test_scores_w_tta.npy'):
            print('no frozen result for', ds, bb, seed, ent); continue
        a = np.load(f'{d}/test_scores_w_tta.npy').astype(np.float64); b = np.load(f'{fz}/test_scores_w_tta.npy').astype(np.float64)
        c = float(np.corrcoef(a, b)[0, 1]); worst = min(worst, c)
        r = float(np.max(np.abs(a - b) / (np.abs(b) + 1e-6)))
        wa, wb = json.load(open(f))['window'], json.load(open(f'{fz}/result.json'))['window']
        print(f'{ds:5s} {bb:12s} {seed} {ent:13s} 相关 {c:.12f}  最大相对差 {r:.1e}  '
              f'AUROC 差 {wa["AUROC"] - wb["AUROC"]:+.1e}  AUPRC 差 {wa["AUPRC"] - wb["AUPRC"]:+.1e}')
    print('最低相关系数', worst)


if __name__ == '__main__':
    main()
