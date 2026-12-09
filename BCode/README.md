# BCode：主线 B5_5 的精简核心代码

这是冻结版 `baselines/A1/B5_5_rawwit`（主表三种子 207/240）的干净重写，只保留主表配置 `lr_scale=0 flow=16 flow_auth=2 cw_raw=1` 实际运行的路径，算法与计算顺序不变，分数与冻结版逐任务核对一致（见文末）。

## 删掉了什么
- 测试时更新骨干的学习器（M4、B2 分数门、锚点、回放、learn_vis、anchor_gate）：主表配置 `lr_scale=0` 下不运行。
- 探针与已否定的分支：B5_3 分位流、B5_4 流生成器、三视角交叉授权（cross=2）、`flow_frame`、copula 注意力、B6 秩见证、各种诊断开关。
- 恒等的 transport 状态（所有参数为 0 时它就是直接调用骨干，逐值相同）。
- CATCH 骨干和随机骨干的噪声同步（只在附录用到）；MSL/SMAP 与现场集数据（不在主表）。
- 固定成主线取值的开关：相依见证只读原始数据（`cw_raw=1`），整窗口授权（`flow_auth=2`），双视角交叉授权（`cross=1`）。

## 目录
| 文件 | 内容 |
|---|---|
| `run.py` | 一个任务 =（数据集实体, 骨干, 种子）：标定 → 测试流按批先打分再适应 → 存分数与 result.json |
| `bcore/method.py` | 方法主体 `B55`：五个部件与标定；全局配置常数在文件开头 |
| `bcore/witness.py` | 形状见证网络（轴向注意力，训练段自监督：掩码形状重构 + 振幅预测），kNN 距离 |
| `bcore/flow.py` | 保序流（逐通道严格递增分段线性）、相依见证（训练边缘下的高斯 copula 条件残差） |
| `bcore/backbones.py` | 四个冻结骨干：MLP、TimesNet（CANDI 实现）、PatchTST、iTransformer（Time-Series-Library） |
| `bcore/data.py` | 数据管线（与基准、各基线完全相同） |
| `ckpt/` | 形状见证网络权重（五个主表数据集 × 种子 0–2，拷自冻结版；缺失时自动在训练段上训练并缓存） |
| `tools/verify.py` | 与冻结版逐任务比分数 |

## 方法的五个部件（对应 `bcore/method.py`）
| 部件 | 作用 | 代码 |
|---|---|---|
| M1 形状见证 | 每批逐通道判断"动态是否正常"：片段形状表示到参照的 kNN 距离、对数振幅，都要落在训练+验证的范围内，得到 a_c ∈ {0,1} | `_witness`、`_knn_union` |
| M2 跟随器 | 每通道一个正常水平 m；a_c = 1 时移到本批水平，否则不动；骨干看到 x − o，o = m 超出训练范围的部分 | `Follower`、`_set_offset` |
| B4 交叉授权 | 批水平落在正常带内的通道，把本批动态并入见证参照、扩宽振幅区间 | `_admit` |
| M3 水平证据 | 分数 = 骨干误差 + kl·(1 − a)·Δl²，Δl 为窗口水平超出正常带的距离，kl 为骨干对水平平移的不敏感度 | `_evidence`、`calibrate` 中的 kl |
| B5 保序流 + 相依见证 | 骨干前逐通道的保序流是唯一在线学习的部件（每批 Adam 一步），只从相依见证判为"通道关系正常"的窗口学习 | `adapt`、`flow.py` |

每批的顺序：`score`（见证判决 → 打分）→ `adapt`（交叉授权 → 跟随器 → 保序流一步）。

## 运行
```bash
cd /data/datasets/zpz/warehouse/TSA/BCode
../.venv/bin/python run.py --ds SMD --entity machine-1-1 --backbone MLP --seed 0
../.venv/bin/python run.py --ds PSM --backbone PATCHTST --seed 0      # 非 SMD 数据集实体名同数据集名
```
- 骨干：`MLP`、`TIMESNET`、`PATCHTST`、`ITRANSFORMER`；数据集：`SMD`（28 台机器）、`PSM`、`SWaT`、`GECCO`、`PUMP`。
- 输出：`out/<数据集>/<骨干>/seed<k>/<实体>/alpha<α>/B5_5/`，含 `test_scores_w_tta.npy`、`result.json`（阈值、窗口指标）。
- 环境变量：`BCODE_DATA`（数据目录）、`BCODE_BACKBONES`（预训练骨干目录）、`BCODE_CKPT`（见证权重目录）。
- 计数（与主表同口径）：`benchmark/code/v1_point_metrics.py LABEL 'BCode/out/*/*/seed*/*/alpha*/B5_5/result.json'`。

## 与冻结版的一致性
`tools/verify.py` 逐任务比较 BCode 与 `results/A1/B5_5_rawwit` 的分数。核对结果见下（种子 0，五个数据集 × 四个骨干，SMD 取 machine-1-1）。

| 核对（12-08，批 bcodev，20 个任务） | 结果 |
|---|---|
| 分数相关系数 | 最低 0.99999999998（20 个任务中 13 个打印为 1.000000000000） |
| 最大逐窗口相对差 | ≤ 7.6e-4（GPU 浮点级，来自运算顺序） |
| 窗口 AUROC / AUPRC 差 | ≤ 1.1e-6 |

核对用的输出就在 `out/` 下，可以用 `../.venv/bin/python tools/verify.py` 复查。
