"""第 2 步：波动率预测 + 波动率目标仓位。

模块：

* ``vol.target``     V1 目标：log RV_{t+1:t+5}
* ``vol.features``   V3 特征（HAR 分量、|收益|、Parkinson、成交量变化、负收益、VIX / 市场 RV）
* ``vol.baselines``  V2 基准：历史波动率、EWMA、HAR
* ``vol.models``     LightGBM、HAR + LightGBM 残差、walk-forward 循环和方差校准
* ``vol.forecast``   在第 1 步的 walk-forward 划分上生成 SPY / 个股的样本外预测
* ``vol.evaluation`` V4：对数 MSE、QLIKE、Mincer–Zarnowitz、Diebold–Mariano
* ``vol.targeting``  V5：``vol_target_returns``、``apply_positions``、``buy_and_hold``（第 3 步也用）
* ``vol.portfolio``  第 1 步选股组合的日收益和持仓篮子的事前波动率
* ``vol.data``       VIX 缓存、对数收益、填充日识别

结果和说明见 ``vol/README.md``；一条命令重跑：``python -m experiments.vol_run_all``。
"""
