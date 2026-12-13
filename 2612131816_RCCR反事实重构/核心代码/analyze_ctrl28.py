"""Step 28 第 7 节受控验证汇总：python analyze_ctrl28.py > <报告目录>/受控验证.txt
事先判定（每个任务同时满足，5 个任务中至少 4 个）：
  ① C3 综合扰动恢复 MSE（LA_level/amp/spike/order 与 CO 五类等权）< C2
  ② N0（无干预正常窗口）C3 修复 RMS 中位数 ≤ 0.1 × 注入异常 RMS 中位数（均按整窗全部单元）
  ③ 正常残差不普遍膨胀：N0 上 S_C3 / S_C1 中位数 ≤ 1.2
  ④ 原始异常残差不明显抵消：异常样本上 S_C3 / S_C1 中位数 ≥ 0.9"""
import glob, json
import pandas as pd

OUT = '/data/datasets/zpz/warehouse/TSA/results/A1/B8_0_rccr/controlled'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)
R = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/*/*/seed0/*.json'))]
rows = []
for z in R:
    j = z['判定']
    rows.append(dict(任务=f"{z['ds']}×{z['backbone']}", C1综合MSE=z['C1_综合恢复MSE'], C2综合MSE=z['C2_综合恢复MSE'], C3综合MSE=z['C3_综合恢复MSE'],
                     N0修复RMS_C3=z['C3_N0_修复RMS中位'], 注入RMS=z['注入异常RMS中位'], N0_S比C1_C3=z['C3_N0_S比C1中位'], 异常_S比C1_C3=z['C3_异常_S比C1中位'],
                     N0_S比C1_C2=z['C2_N0_S比C1中位'], 异常_S比C1_C2=z['C2_异常_S比C1中位'],
                     判定1=j['恢复MSE_C3低于C2'], 判定2=j['正常修复RMS不超10pct'], 判定3=j['正常残差不膨胀'], 判定4=j['异常残差不抵消'],
                     训练损失首末=f"{z['train']['train_loss'][0]:.4g}→{z['train']['train_loss'][-1]:.4g}", 骨干不变=z['backbone_unchanged']))
D = pd.DataFrame(rows).set_index('任务'); D['全部满足'] = D[['判定1', '判定2', '判定3', '判定4']].all(1)
print('#### 事先判定（每任务同时满足，至少 4/5）')
print(D.round(4).to_string()); print(f"\n全部满足的任务：{int(D['全部满足'].sum())}/{len(D)}；各项：", {k: int(D[k].sum()) for k in ['判定1', '判定2', '判定3', '判定4']})
print('\n#### 各场景（恢复 MSE / 修复 RMS 中位 / 分数 S 中位 / 骨干重构变化中位）')
sc = ['N0', 'SH', 'LA_level', 'LA_amp', 'LA_spike', 'LA_order', 'CO', 'UNI_early', 'UNI_late']
for z in R:
    print(f"-- {z['ds']}×{z['backbone']}")
    t = pd.DataFrame({br: {k: f"{z[f'{br}_{k}_恢复MSE']:.3g} / {z[f'{br}_{k}_修复RMS中位']:.3g} / {z[f'{br}_{k}_S中位']:.3g} / {z[f'{br}_{k}_骨干重构变化中位']:.3g}" for k in sc} for br in ('C1', 'C2', 'C3')})
    print(t.to_string())
print('\n#### 异常类型对 N0 的 AUROC（分数区分能力；C1 = 不修复，C2 = 确定性，C3 = 学习式，D_id = 修复器单独）')
for z in R:
    t = pd.DataFrame({br: {k: z[f'{br}_{k}_AUROC对N0'] for k in ['LA_level', 'LA_amp', 'LA_spike', 'LA_order', 'CO', 'SH', 'UNI_early', 'UNI_late']} for br in ('C1', 'C2', 'C3', 'D_id')})
    print(f"-- {z['ds']}×{z['backbone']}"); print(t.round(3).to_string())
print('\n#### 不可辨识反例：UNI_late（偏移 +4 且参照已跟随）与 SH（正常迁移）的 C3 分数中位')
for z in R:
    print(f"  {z['ds']}×{z['backbone']}: UNI_late {z['C3_UNI_late_vs_SH_S中位'][0]:.4g}  SH {z['C3_UNI_late_vs_SH_S中位'][1]:.4g}；UNI_early 恢复 MSE C3 {z['C3_UNI_early_恢复MSE']:.3g} vs UNI_late {z['C3_UNI_late_恢复MSE']:.3g}")
