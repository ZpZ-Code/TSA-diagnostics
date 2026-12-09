# GPT 分析审阅：BCode 代码参考目录

## 1. 目录定位

根据本目录 README，BCode 是冻结版 B5_5 的精简核心代码重写，README 明确写明它对应 B5_5 主表207/240，并与冻结版逐任务核对。它不是 B5_8_leanfix 的正式源码。

新对话接手时必须区分：
- BCode：B5_5精简重写，用于理解早期方法结构和复核旧实现；
- B5_8_leanfix：后续经过精简、时序修复、正式冻结验收的当前基准，源码在外部工作区路径 baselines/A1/B5_8_leanfix；
- TSA-diagnostics：主要保存诊断报告、脚本、CSV和交接文档。

不要把BCode的输出或配置直接当成B5_8的结果。

## 2. BCode 代码结构

| 文件/目录 | README 所述作用 |
|---|---|
| run.py | 单任务运行入口：标定、测试流按批先打分再适应、保存分数和result.json |
| bcore/method.py | B55方法主体与全局配置 |
| bcore/witness.py | 轴向注意力形状见证网络、训练段自监督任务和kNN距离 |
| bcore/flow.py | 逐通道严格递增分段线性保序流、相依见证 |
| bcore/backbones.py | MLP、TimesNet、PatchTST、iTransformer四种冻结Backbone |
| bcore/data.py | 与基准、各基线共用的数据管线 |
| ckpt/ | 五个主表数据集、种子0–2的形状见证权重 |
| tools/verify.py | BCode与冻结B5_5逐任务分数核对 |
| out/ | 按数据集/骨干/种子/实体/α保存运行输出 |

README描述的B5_5五个部件：
1. 形状见证；
2. Follower；
3. B4交叉授权；
4. 水平证据；
5. 保序流与相依见证。

B5_7/B5_8精简版已经删除原形状见证网络和相关kNN逻辑，并固定kl=1，因此不能把BCode的五部件列表原样当成B5_8架构。

## 3. 可复核的一致性证据

README报告：种子0、五数据集×四Backbone、SMD取machine-1-1，共20个任务；BCode与B5_5分数相关最低0.99999999998，最大逐窗口相对差不超过7.6e-4，窗口AUROC/AUPRC差不超过1.1e-6。

这证明BCode可作为B5_5代码参考。不能由此推出它与B5_8等价。

## 4. 对新研究的建议

- 阅读BCode时，把它用于理解Follower、Flow、水平证据和旧授权逻辑。
- 若要开发Step7，必须从真实B5_8_leanfix源码建立独立副本；不能仅在BCode上改写后就称为基于B5_8。
- 新实验应固定B5_8+G2为对照，记录代码commit、配置、随机种子和运行命令。
- 不覆盖BCode的旧权重和输出。
- BCode/ckpt中的.pt文件是二进制权重，本审阅只根据目录和README描述其用途，没有逐个加载或验证checkpoint内容。

## 5. 接手提醒

本目录README是理解BCode的入口。若要审计实际实现，应进一步读取bcore/method.py、flow.py、backbones.py和tools/verify.py。当前核心研究进度、Step7状态和KDD目标以仓库根目录gpt分析审阅.md为准。