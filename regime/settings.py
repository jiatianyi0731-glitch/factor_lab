"""第 3 步（HMM 市场状态）的全部参数。公共参数（成本、种子、保留集日期）取自根目录 config。"""
from __future__ import annotations

import config

# R1 输入
RV_WINDOW = 20                 # 过去 20 天实现波动率（含当天）
TRADING_DAYS = 252

# R2 模型
N_STATES_GRID = (2, 3)
N_INIT = 10                    # 每次拟合的随机初值个数，取对数似然最高的
N_ITER = 500                   # EM 最多迭代次数
TOL = 1e-4                     # EM 收敛阈值（对数似然的变化）
SEED = config.SEED
# 扩展窗口：第一次拟合用 2005-01..2007-12 的数据，从 2008 年起每年 1 月 1 日之前重新拟合一次，
# 拟合好的参数用于整个当年。这样 2008–09 年的危机也在样本外。
FIRST_TEST_YEAR = 2008

# R4 策略
THRESHOLDS = (0.5, 0.7)        # 高波动状态的滤波概率超过它就降仓
LOW_POSITIONS = (0.5, 0.0)     # 降到的仓位
CONFIRM_DAYS = (1, 2, 3)       # 信号连续几天一致才调仓（1 = 不确认，作对照）
COST_BPS = config.COST_BPS     # 单边 10bp，按成交金额（仓位变化）计
# 主方案（看结果之前定好）：2 状态、阈值 0.5、降到 0、确认 2 天
PRIMARY = dict(n_states=2, threshold=0.5, low_pos=0.0, confirm=2)

# 和第 2 步波动率目标的共同比较期（第 1 步 walk-forward 的第一个测试日）
COMMON_START = "2011-01-01"
DEV_END = config.HOLDOUT_START  # 不含；保留集不碰

# 结果检查用的危机时段
CRISES = [
    ("2008-09 金融危机", "2008-09-15", "2009-03-31"),
    ("2011-08 美债降级", "2011-08-01", "2011-08-31"),
    ("2020-03 新冠", "2020-03-01", "2020-03-31"),
    ("2022 加息熊市", "2022-01-01", "2022-12-31"),
]
