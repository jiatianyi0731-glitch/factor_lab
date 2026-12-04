# 提交号对照表（Commit map）

2026-12-04 公开前改写过一次 git 历史：把作者邮箱换成占位地址，并从历史里删掉第三方数据文件（成分股名单、变更表、模拟盘成分股快照）和一个内网地址。文件内容和提交时间都没有改，但所有提交号都变了。

报告、预先登记、保留集运行记录（`experiments/results/capstone_holdout.attempts.log`）和模拟盘账本里写的是**旧**提交号。用这张表查对应的新提交号。

The git history was rewritten once before publication (2026-12-04): author emails replaced with a placeholder; third-party data files and one private network address removed from all past commits. File contents and timestamps are unchanged, but every commit hash changed. Documents, the holdout attempts log and the paper-trading ledger quote the **old** hashes; use this table to find the new ones.

| 旧 old | 新 new | 时间 date | 提交说明 subject |
|---|---|---|---|
| `4539858` | `cf4ea55` | 2026-11-18 21:17 | Set up factor_lab: Python 3.11 venv via uv, config, test harness |
| `9bcead5` | `68051ac` | 2026-11-18 21:20 | S1: download S&P 500 + SPY daily bars, cached loader, universe |
| `5f682e3` | `de1d575` | 2026-11-18 21:21 | S4: walk-forward splits with embargo, hold-out guard |
| `99fb648` | `5924a46` | 2026-11-18 21:21 | S2: eight price/volume features with cross-sectional rank normalisation |
| `f11aed2` | `1b4dc0b` | 2026-11-18 21:21 | S3: 5-day forward return labels, demeaned per date |
| `d18ef00` | `0ba8c55` | 2026-11-18 21:25 | S5: momentum / ridge / LightGBM models, walk-forward weekly rank IC |
| `94e5cbd` | `12887d7` | 2026-11-18 21:26 | S6: weekly long-only top-10% backtest vs SPY, long-short, turnover variants |
| `8e9c785` | `bc00d23` | 2026-11-18 21:31 | Placebo checks; break prediction ties randomly in the backtest |
| `0c005ce` | `4ae21ca` | 2026-11-18 21:33 | S7: robustness by sub-period, cost and training window; freeze hold-out settings |
| `6079b80` | `2b231e6` | 2026-11-18 21:34 | S7: single hold-out run (2024-11-01..2026-11-18) with frozen settings |
| `0a8f8db` | `9a926f3` | 2026-11-18 21:40 | README: step-1 results, environment setup, known biases, public interfaces |
| `83c04e5` | `3441e47` | 2026-11-18 21:44 | Step 3: add hmmlearn 0.3.3 dependency |
| `0e8d50a` | `40576be` | 2026-11-18 21:50 | Step 3 R1-R3: HMM inputs, GaussianHMM fits, causal forward filter |
| `3d8d196` | `8228c2b` | 2026-11-18 21:58 | Step 3 R4: HMM regime timing on SPY, sensitivity, placebo, comparison with vol targeting |
| `0b7655b` | `2a45dab` | 2026-11-18 21:59 | Step 4 T1-T2: generic EDGAR pipeline, acceptance-time alignment, HTML parsing, anonymisation, versioned score store |
| `74611a9` | `4ce4738` | 2026-11-18 22:19 | Step 4 T3-T6 code: FinBERT/Qwen scorers, sentiment features, event study, experiment scripts |
| `0790f2a` | `2680000` | 2026-11-18 22:23 | 第 2 步 V1–V4：波动率目标、HAR/EWMA/历史波动率基准、LightGBM、评估指标 |
| `416c985` | `e55e10c` | 2026-11-18 22:23 | 第 2 步结果：预测评估、波动率目标、安慰剂，一条命令重跑 |
| `b1b8635` | `6aebbdf` | 2026-11-18 22:23 | 第 2 步 V5：波动率目标仓位和第 1 步选股组合的日收益重建 |
| `08ac8de` | `25a9135` | 2026-11-18 22:28 | Step 4: merge hard-wrapped lines before sentence split; per-batch request-rate log |
| `73d018b` | `554cff1` | 2026-11-18 22:28 | Step 4: cross-process SEC rate limiter (fcntl lock file), so concurrent step-4/5 downloads stay under 8 req/s combined |
| `ec62b88` | `1aa90d5` | 2026-11-18 22:31 | Step 4: TEXT_SCORES_DIR env override for score store (tests/dry runs) |
| `7b9fc19` | `8c0b3a1` | 2026-11-18 22:35 | Step 3: rerun three-way comparison against final step-2 vol.targeting (e55e10c) |
| `1df3ff0` | `9cd3dbc` | 2026-11-18 23:29 | Step 4: Mac -> Windows PC -> Mac scoring flow |
| `e282b90` | `cb52c4e` | 2026-11-18 23:30 | Step 4: text/README.md draft (methods, EDGAR interface for step 5, Mac -> PC -> Mac flow) |
| `73ecdf9` | `9243e7c` | 2026-11-18 23:57 | Step 4 PC flow: check SMB mount before copy (report, never auto-mount), verify copy, PC run path and no-sleep notes |
| `9f8ab1c` | `5819d11` | 2026-11-19 13:26 | text: Qwen scoring v2 (constrained single-token fields, 7-level logprob expectation) |
| `1588df3` | `c7291a3` | 2026-11-19 13:35 | text/pc: ignore FAILED.txt left by an interrupted older run |
| `4dd3e18` | `55339d3` | 2026-11-19 13:35 | text/pc: tell runs apart by log start time, not mtime |
| `7e704a0` | `f22cda7` | 2026-11-19 14:23 | text: cap CUDA memory and default to 8 x 16k-token batches for qwen-v2 |
| `0643e10` | `b3d6f3a` | 2026-11-19 14:40 | text: dedupe scores by accession on load and report duplicates |
| `44c4548` | `95b2a77` | 2026-11-20 13:56 | 第 4 步：用 qwen-v2 跑完 T2、T4–T6，填写 README 结果 |
| `c87084d` | `ca051f4` | 2026-11-20 13:56 | 第 4 步：记录 T4 不打开保留集的决定 |
| `50c6525` | `b6cc4e4` | 2026-11-20 15:44 | 第 5 步 N1：10-K 业务描述向量和公司关联网络 |
| `5f7787f` | `e1c7946` | 2026-11-20 18:22 | 第 5 步 N2：关联公司领先-滞后检验、行业对照、安慰剂、加入 LightGBM，写 README |
| `6fc5ec3` | `914b088` | 2026-11-20 18:35 | 收尾：预先登记的策略设定（主策略 + 3 个变体），在开发期组合回测之前写定 |
| `70fc993` | `61ced3c` | 2026-11-20 18:43 | 收尾阶段 A：预先登记、开发期结果、保留集一次性运行脚本（未运行） |
| `0884c7a` | `ddec3a7` | 2026-11-20 18:46 | 收尾阶段 B：保留集结果原样记录（只跑一次） |
| `8ec4587` | `dcb4590` | 2026-11-20 18:49 | 收尾：总报告 REPORT.md 和汇总图 |
| `d28aca4` | `ae02522` | 2026-11-21 20:24 | 模拟盘前向检验：冻结预先登记的策略，从 2026-11-23 起逐期纸面记录 |
| `de81a10` | `b7b61df` | 2026-11-21 20:24 | 模拟盘：等待首个调仓日 2026-11-27 |
| `26e3a66` | `ca48278` | 2026-11-21 20:32 | 评审后的稳健性补充：次日开盘成交、多重检验折算 |
| `467ebfb` | `a00263c` | 2026-11-27 16:55 | 模拟盘：2026-11-27 调仓目标持仓（准时，50 只） |
| `28dc111` | `62973b9` | 2026-11-27 16:56 | 模拟盘：2026-11-27 日净值（新增 1 天，其中补跑 0 天） |
| `a0d7697` | `c12e5f6` | 2026-11-30 16:20 | 模拟盘：2026-11-30 日净值（新增 1 天，其中补跑 0 天） |
| `a8b5aaa` | `f8b6002` | 2026-12-01 17:24 | 模拟盘：2026-12-01 日净值（新增 1 天，其中补跑 0 天） |
| `bdb4f2c` | `569a0ee` | 2026-12-02 16:38 | 模拟盘：2026-12-02 日净值（新增 1 天，其中补跑 0 天） |
| `4c49500` | `81c836d` | 2026-12-03 22:40 | 模拟盘：2026-12-03 日净值（新增 1 天，其中补跑 0 天） |
| `2dd94b3` | `f2a1dc4` | 2026-12-04 00:32 | 新增英文 README_EN.md：三句话摘要、五步结果表、保留集结果表、幸存者偏差与多重检验、反思、模拟盘说明 |
| `407c80a` | `7bbb27a` | 2026-12-04 00:42 | 公开前整理：第三方数据不入库、去掉个人网络地址、加 MIT 许可 |
| `573e38e` | `2e51c1e` | 2026-12-04 00:56 | 可复现性：干净 clone 按 README_EN 跑通；行情清单、--price-only、VIX 一并下载 |
| `2f85411` | `0e1eab4` | 2026-12-04 00:57 | README_EN：更新干净 clone 的测试数（295 通过、2 个需要 8-K 数据而跳过） |
