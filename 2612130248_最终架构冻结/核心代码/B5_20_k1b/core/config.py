"""全局配置：所有数据集、骨干共用一套。数值与 B5_8_leanfix（bcore/method.py、bcore/flow.py）及 B5_14_arch 逐个相同。
B5_20 的 K1b 评分授权不新增常数：片段长 SEG、分位 W_Q 与批振幅区间共用。
这里把原先散落在各处的字面常数集中列出，只为可审计；任何一个都不在本版本中调整。"""
from .data import WIN                 # 基准窗口长 10

B = 256                               # 测试批大小（协议）
CHUNK = 256                           # 骨干前向的分块大小（= B，只影响显存）

# ---- 振幅见证 ----
SEG = 64                              # 片段长度（以窗口末点结尾）
S_MIN = 0.01                          # 残差标准差下限（对数振幅下限 log S_MIN）
W_Q = 0.995                           # 振幅区间：训练+验证批统计量的 [1−W_Q, W_Q] 分位
AMP_CAL_STRIDE = 64                   # 标定振幅区间时批统计量的步长

# ---- 水平见证 / 跟随器 ----
N_BLOCKS = 8                          # 批水平 = 各块中位数的中位数
SK = 8                                # sd = max(sd0, MAD_C × 最近 SK 个批水平增量的中位数)
SK_MIN = 4                            # 增量够 SK_MIN 个才更新 sd
MAD_C = 1.4826
LEVEL_RANGE_Q = (0.005, 0.995)        # 训练批水平熟悉范围 [lo_b, hi_b]
HW_MIN = 0.05                         # 半宽下限
SD0_FRAC = 0.02                       # sd0 ≥ SD0_FRAC × 半宽
Z_Q = 0.99                            # 正常带系数 z：验证段后半 |窗口水平 − m| / sd 的分位
Z_DEFAULT = 3.0                       # 验证段太短（没有后半）时的 z

# ---- 保序流 / 相依见证 ----
FLOW_K, FLOW_LR = 16, 0.01            # 段数、Adam 步长
FLOW_RANGE_Q = (0.001, 0.999)         # 保序流定义域：训练逐点分位
FLOW_NSUB = 200000                    # 求定义域分位时的等距子样本上限
DEP_TAIL = 10                         # 相依见证：窗口最后 DEP_TAIL 点的平均
DEP_NREF = 20000                      # 训练边缘 CDF 的参照点数
DEP_KEEP_STD = 1e-3                   # 正态分数标准差不超过它的通道不进相依模型
DEP_RIDGE = 1e-3                      # 协方差脊
DEP_Q = 0.99                          # 学习授权阈值：验证窗口相依残差的分位
DEP_NVAL = 8192                       # 求阈值的验证窗口数上限（等距）
QUANTILE_MAX = 8_000_000              # torch.quantile 元素上限，超过则等距抽行
