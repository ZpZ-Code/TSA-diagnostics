"""只算 MLP 与 TimesNet：7 个公开集（SMD、PSM、SWaT、GECCO、PUMP + MSL、SMAP 全通道）的格子与绝对指标。
python stat_MLP_TN.py > summary_MLP_TN.txt
主表 5 集：Step 19（诊断/2612111654_时间记忆/逐任务指标.csv，K0 = B5_14、K1b）+ Step 16 严格轨道基线（与 analyze19 §6 同口径）；
MSL/SMAP：本目录 逐运行指标_四骨干.csv（公共通道）。集级 = 实体平均 → 三种子平均；格子对四基线最好者。"""
import pandas as pd

T = '/data/datasets/zpz/warehouse/TSA/诊断'
BASE = ['NoTTA', 'M2N2', 'CANDI', 'TAFAS']; OURS = ['K0', 'K1b']; BB = ['MLP', 'TIMESNET']
MP = ['pt_AUC-ROC', 'win_AUPRC', 'pt_VUS-PR', 'pt_F1@alpha']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
K = ['方法', '集', '实体', '骨干', '种子', 'alpha']

M = pd.read_csv(f'{T}/2612111654_时间记忆/逐任务指标.csv', low_memory=False)
pub5 = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
X = M[(M['阶段'] == 'full') & M['集'].isin(pub5) & M['分支'].isin(OURS)].rename(columns={'分支': '方法'})
s16 = pd.read_csv(f'{T}/2612101417_主线完整验收/逐运行指标_两轨道.csv', low_memory=False)
s16 = s16[(s16['轨道'] == '严格') & s16['方法'].isin(BASE)].merge(X[['集', '实体', '骨干', '种子']].drop_duplicates(), on=['集', '实体', '骨干', '种子'])
N = pd.read_csv(f'{T}/2612121029_MSL_SMAP全通道四骨干/逐运行指标_四骨干.csv', low_memory=False)
N = N[N['公共']].rename(columns={'分支': '方法'}); N['方法'] = N['方法'].replace({'B5_14(K0)': 'K0'})
D = pd.concat([s16[K + MP], X[K + MP], N[K + MP]], ignore_index=True)
D = D[D['骨干'].isin(BB)]

gm = D.groupby(['方法', '集', '骨干', 'alpha', '种子'])[MP].mean().groupby(['方法', '集', '骨干', 'alpha']).mean()
best = pd.concat([gm.xs(b, level='方法') for b in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
W = {br: gm.xs(br, level='方法').reindex(best.index)[MP] > best[MP] for br in OURS}

print('#### 1. 格子（MLP + TimesNet，每集 2 骨干 × 4 指标 × 3 α = 24 格）')
t = pd.DataFrame({br: W[br].sum(1).groupby(level=[0, 1]).sum() for br in OURS}).unstack('骨干')
t.columns = [f'{a}_{b}' for a, b in t.columns]
for br in OURS:
    t[f'{br}_合计'] = t[f'{br}_MLP'] + t[f'{br}_TIMESNET']
print(t.to_string())
pub5 = ['SMD', 'PSM', 'SWaT', 'GECCO', 'PUMP']
for br in OURS:
    w = W[br]; i5 = w.index.get_level_values(0).isin(pub5)
    print(f'{br}: 主表 5 集 {int(w[i5].values.sum())}/{int(w[i5].size)}，MSL+SMAP {int(w[~i5].values.sum())}/{int(w[~i5].size)}，'
          f'7 集合计 {int(w.values.sum())}/{w.size}（{w.values.mean():.1%}）  按指标', w.sum().to_dict())
for s in (0, 1, 2):
    g = D[D['种子'] == s].groupby(['方法', '集', '骨干', 'alpha'])[MP].mean()
    bs = pd.concat([g.xs(b, level='方法') for b in BASE], keys=BASE).groupby(level=[1, 2, 3]).max()
    print(f'种子 {s}:', {br: int((g.xs(br, level='方法').reindex(bs.index)[MP] > bs[MP]).values.sum()) for br in OURS})

print('\n#### 2. 绝对指标（α=1；F1 为三 α 平均；实体平均 → 三种子平均），按集 × 骨干')
a1 = D[D.alpha == 1.0].groupby(['方法', '集', '骨干', '种子'])[MP[:3]].mean().groupby(['方法', '集', '骨干']).mean()
f1 = D.groupby(['方法', '集', '骨干', '种子'])['pt_F1@alpha'].mean().groupby(['方法', '集', '骨干']).mean()
tab = a1.join(f1)
for m in MP:
    u = tab[m].unstack('方法')[BASE + OURS]; u['最好基线'] = u[BASE].max(1)
    print(f'-- {m}'); print(u.round(4).to_string())

print('\n#### 3. 7 集 × 2 骨干等权平均（14 个集×骨干组合）')
avg = tab.groupby('方法').mean().reindex(BASE + OURS)
print(avg.round(4).to_string())
print('-- 主表 5 集'); print(tab[tab.index.get_level_values('集').isin(pub5)].groupby('方法').mean().reindex(BASE + OURS).round(4).to_string())
print('-- MSL+SMAP'); print(tab[~tab.index.get_level_values('集').isin(pub5)].groupby('方法').mean().reindex(BASE + OURS).round(4).to_string())
