# 模拟盘（纸面交易）前向检验

保留集已经被看过两次。唯一干净的样本外数据，是从今天开始的真实行情。这里把收尾时预先登记的策略**原样冻结**，从 2026-11-23 起逐期记录持仓和收益，半年到一年后再看。

**只记录，不下任何真实订单，不连接任何券商账户或交易接口。**

## 跟踪什么

| 线 | 设定 |
|---|---|
| 主策略 | `capstone/spec.py` 的 `MAIN`：LightGBM 价格特征 · 前 10% 等权只做多 · 每两周调仓 · 波动率目标 15%（持仓篮子的 EWMA）· 单边 10bp |
| 变体 2 | 同样的选股，不加波动率目标 |
| SPY 买入持有 | |
| SPY + 波动率目标 15% | SPY 自己的 EWMA，5 个百分点不调整区间，10bp |

- 设定直接引用 `capstone/spec.py`。每次运行先核对设定哈希，不等于 `fda75f5b063dfddd` 就拒绝运行。
- 没有新增任何可调参数：`python -m paper.run` 没有命令行参数。前向检验自己的规则（起点、截止时间、成交假设等）写在 `paper/frozen.py` 的 `PROTOCOL` 里，它的哈希也写进每条记录。
- 成交假设有两种：
  - 主口径：调仓日**收盘价**成交，和预先登记一致；
  - 补充口径：**下一个交易日开盘价**成交。

## 怎么运作

1. **起点**：2026-11-23（周一）以后的第一个周末交易日，即 **2026-11-27（周五，感恩节后半天交易）**，收盘建仓。之后每两周调仓一次。按节假日表，接下来几次是 12-11、12-24（圣诞节周五休市）、2027-01-08。起点之前的收益一概不算。
2. **股票池**：每次运行都从维基百科抓当时的标普 500 名单，抓取方式和 `data/download.py` 相同，但不会改写 `data/sp500_constituents.csv`。
   - 名单按内容存成快照，放在 `paper/universe/snapshots/`；每次抓取的时间和来源都记进 `paper/universe/fetch_log.jsonl`（带哈希链）。
   - 前向检验天然没有幸存者偏差。
   - 被剔除或退市的股票照常在下一个调仓日卖出，按最后可得的价格结算。
3. **模型**：每 6 个月一个模型期，从起点开始滚动，规则和保留集的 walk-forward 一样。
   - 每期在第一个调仓日训练一次，用调仓日之前 5 年的数据，中间隔 5 个交易日。
   - 第一次训练在 2026-11-27 收盘后。
   - 模型文本存在 `paper/models/`，哈希写进账本。
4. **行情**：用 yfinance 下载到单独的 `paper/cache/prices.parquet`，这个文件不进 git。`data/cache/` 一个字节都不碰，已有的结果都能照样复现。
5. **防事后修改**：每个调仓日，在**收盘后、下一个交易日美东 9:30 开盘前**生成目标持仓，写进 `paper/ledger/positions.jsonl`，并且**马上单独 git 提交**。提交时间就是「事先记录」的证明。
   - 每条记录包括：生成时间、数据截止日、设定哈希、代码提交号、成分股快照的哈希、模型的哈希、持仓和权重、所有股票的预测，以及上一条记录的 SHA-256（哈希链）。
   - 每日净值写进 `paper/ledger/daily.jsonl`，结构相同。
   - 生成持仓用到的代码有未提交的改动时，拒绝写记录，否则记录里的提交号就对不上实际运行的代码。
6. **补跑**：Mac 睡眠或关机错过了运行，下次运行会按**正确的调仓日**补算。
   - 补算时只用调仓日及以前的价格，测试里检查过补算结果和准时运行的完全相同。
   - 补算的记录标 `late=true`，并写明实际生成时间。报告里准时和补跑分开统计。
   - 补跑时如果没有当天抓到的名单，就用之后最早的一份，并去掉 `date_added` 晚于调仓日的股票。这种情况下，调仓日之后才被剔除的股票找不回来，记录的 `universe.method` 会写明。
7. **报告**：每个交易日更新 `paper/REPORT.md`、`paper/nav.csv` 和 `paper/figures/nav.png`。内容包括：
   - 累计收益、夏普、最大回撤、相对 SPY 的表现；
   - 准时和补跑的次数；
   - 每个调仓日的 IC；
   - 「样本多久之后才有统计意义」。

## 定时运行（macOS launchd，用户级，不需要 sudo）

- 任务文件：`~/Library/LaunchAgents/com.factorlab.papertrade.plist`。
- 每小时第 20 分钟运行一次 `paper.run`，开机或登录时也运行一次。
  - `paper.run` 自己按**美东时间**判断有没有该做的事：某个交易日美东 17:00 以后、而且这一天还没记录时，才下载数据、生成记录；其余时候一秒内退出。
  - 这样不管 Mac 的时区是什么、夏令时怎么切换都不会错。现在 Mac 是美国中部时间，所以实际是每个交易日中部 16:20（美东 17:20）处理当天的数据。
  - 如果那时 yfinance 还没有当天的数据，一小时后自动重试。
- Mac 睡眠期间错过的运行，唤醒后会补跑一次；关机期间错过的，开机登录后补跑。只要在下一个交易日美东 9:30 前补上，就仍然算准时。
- 日志：`paper/logs/run.log`、`launchd.out.log`、`launchd.err.log`。

查看状态：

```bash
cd ~/Project/factor_lab && .venv/bin/python -m paper.status
```

```bash
launchctl print gui/$(id -u)/com.factorlab.papertrade | grep -E "state|last exit code|runs"
```

停用：

```bash
cd ~/Project/factor_lab && .venv/bin/python -m paper.schedule uninstall
```

老写法也可以停用：

```bash
launchctl unload ~/Library/LaunchAgents/com.factorlab.papertrade.plist
```

重新启用：

```bash
cd ~/Project/factor_lab && .venv/bin/python -m paper.schedule install
```

手动跑一次（和定时任务做的事完全一样，重复跑不会产生重复记录）：

```bash
cd ~/Project/factor_lab && .venv/bin/python -m paper.run
```

## 需要注意

- **Mac 要定期开机联网**。最好每个交易日晚上（北京时间第二天早上）开着。
  - 偶尔错过没关系，会补跑并标 `late`。
  - 但补跑的记录不算「事先记录」，长期关机会让这份前向检验的说服力打折扣。
- **不要改 `capstone/spec.py`**，改了哈希就对不上，模拟盘会拒绝运行。
- **不要手工编辑 `paper/ledger/`**：哈希链会断，模拟盘会拒绝继续写。
- 自动提交只提交 `paper/` 下自己的文件，不会碰别的未提交改动，也不会 push。
- 节假日表写到 2028 年底。到期前 90 天，报告里会提醒更新 `paper/tradingcal.py`。
- 实现上的几处细节（都沿用原代码，或者是前向检验必须的）：
  - **主策略第一天空仓**：和 `capstone.engine.run_strategy` 的写法一致，调仓日当天的波动率预测不用。
  - **篮子 EWMA**：每个周末交易日按当前篮子重新开窗（第 2 步 `basket_vol_features` 的写法）。
  - **预测相同时**：按「日期 + 代码」的哈希排序。第 1 步是按位置用随机数打平，但前向检验每次的股票池都不一样，只能换成这种写法。

## 一年以后怎么看结果

先看 `paper/REPORT.md` 最后一节的标准误表。一年时，夏普的标准误约 ±1.0，相对 SPY 年化超额的标准误约 ±11%。所以一年的前向样本**只能发现明显的问题，不能证明策略有效**。按顺序看：

1. **记录本身干不干净**：
   - 准时的调仓占多少；
   - 哈希链是否完好（`paper.status`）；
   - 每条调仓记录的 git 提交时间是否都早于下一个交易日开盘（`git log --format='%ci %s' -- paper/ledger/positions.jsonl`）。
2. **和开发期是否一致**：
   - 主策略的夏普是否落在「开发期 1.00 ± 2 个标准误」以内；
   - 最大回撤是否远超开发期的 −22%；
   - 调仓期 IC 的均值是否在开发期各测试期 IC 的范围（−0.042 到 +0.046）以内。
3. **最后才看是否跑赢**：
   - 先比 SPY + 波动率目标（把「择时的好处」和「选股的好处」分开），再比 SPY；
   - 收盘成交和次日开盘成交的差，就是收盘成交这个假设的代价。

## 文件

| 文件 | 内容 | 进 git |
|---|---|---|
| `paper/frozen.py` | 冻结的设定（引用 spec.py）和前向检验规则 | 是 |
| `paper/run.py` | 日常运行（定时任务调用） | 是 |
| `paper/tradingcal.py` | 纽交所日历、调仓时间表、截止时间 | 是 |
| `paper/ledger.py` | 只追加的哈希链账本 | 是 |
| `paper/universe.py` / `prices.py` / `model.py` / `sim.py` | 名单、行情、选股、净值 | 是 |
| `paper/report.py` / `status.py` / `schedule.py` | 报告、状态、定时任务 | 是 |
| `paper/rehearse.py` | 演练：把起点假装成过去某天，在单独目录里跑一遍真实流程（不写正式账本） | 是 |
| `paper/ledger/*.jsonl` | 账本 | 是（自动提交） |
| `paper/universe/`、`paper/models/` | 名单快照、模型 | 是（自动提交） |
| `paper/REPORT.md`、`nav.csv`、`figures/nav.png` | 报告 | 是（自动提交） |
| `paper/cache/`、`paper/logs/` | 行情缓存、日志 | 否 |

测试：`tests/test_paper_ledger.py`、`tests/test_paper_sim.py`、`tests/test_paper_run.py`，全部用合成数据，不联网。
