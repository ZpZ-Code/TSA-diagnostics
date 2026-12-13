"""绝对指标汇总（不重复口径对应的数值）：python 结果表.py > 结果表.txt
每个（集, 骨干）：排序指标取我方（与 α 无关）与"四基线 × 三 α 共 12 个配置中最好者"；F1 取三 α 平均，基线每个 α 取四基线最好者再平均。
三种子平均后，按集对四骨干等权平均。主表、现场用在线 B5_20；MSL/SMAP 用离线 K1b 全集（在线缺 122 个 TimesNet 运行，配对子集上两者逐格相同，见 验收.txt）。"""
import os, numpy as np, pandas as pd
T = '/data/datasets/zpz/warehouse/TSA'; HERE = os.path.dirname(os.path.abspath(__file__))
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']; PUB = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']; EXT = ['MSL', 'SMAP']
K = ['方法', '集', '实体', '骨干', '种子', 'alpha']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
Mo = pd.read_csv(f'{HERE}/验收_逐运行指标.csv')
s16 = pd.read_csv(f'{T}/诊断/2612101417_主线完整验收/逐运行指标_两轨道.csv', low_memory=False); s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)]
s14 = pd.read_csv(f'{T}/诊断/2612111654_时间记忆/逐任务指标.csv', low_memory=False); s14 = s14[(s14['阶段'] == 'full') & (s14['分支'] == 'K0')].assign(方法='B5_14')
Bx = pd.read_csv(f'{T}/诊断/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False); Bx = Bx[Bx['公共']]
Bx = Bx[Bx['分支'].isin(BASE + ['K1b', 'B5_14(K0)'])].assign(方法=lambda x: x['分支'].replace({'K1b': '我方', 'B5_14(K0)': 'B5_14'}))
groups = {'主表五集': (pd.concat([Mo[Mo['集'].isin(PUB) & (Mo['方法'] == 'B5_20')].assign(方法='我方'), s16[s16['集'].isin(PUB)], s14[s14['集'].isin(PUB)]]),
                   ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR']),
          'MSL+SMAP（公共通道）': (Bx, ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR']),
          '现场 v3.3': (pd.concat([Mo[~Mo['集'].isin(PUB + EXT) & (Mo['方法'] == 'B5_20')].assign(方法='我方'), s16[~s16['集'].isin(PUB)], s14[~s14['集'].isin(PUB)]]),
                      ['macro_AUROC', 'macro_AUPRC', 'pt_VUS-PR'])}
for nm, (D, rk) in groups.items():
    gm = D.groupby(['方法', '集', '骨干', 'alpha', '种子'])[rk + ['pt_F1@alpha']].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
    rows = {}
    for m in ('我方', 'B5_14', 'NoTTA'):
        x = gm.xs(m, level='方法'); rows[m] = pd.concat([x[rk].groupby(level=[0, 1]).mean(), x['pt_F1@alpha'].groupby(level=[0, 1]).mean()], axis=1)
    bb = pd.concat([gm.xs(b, level='方法') for b in BASE], keys=BASE)
    rows['最好基线'] = pd.concat([bb[rk].groupby(level=[1, 2]).max(), bb['pt_F1@alpha'].groupby(level=[1, 2, 3]).max().groupby(level=[0, 1]).mean()], axis=1)
    T_ = pd.concat(rows, names=['方法']).groupby(['方法', '集']).mean()
    print(f'\n#### {nm}：按集（四骨干等权平均，三种子平均；F1 为三 α 平均）')
    for c in rk + ['pt_F1@alpha']:
        u = T_[c].unstack('方法')[['我方', 'B5_14', 'NoTTA', '最好基线']]; u.loc['平均'] = u.mean()
        u['我方−最好基线'] = u['我方'] - u['最好基线']
        print(f'-- {c}'); print(u.round(4).to_string())
