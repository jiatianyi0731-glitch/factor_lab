# 第 4 步：8-K 情绪因子（`text/`）

给标普 500 公司 2015 年至今的 8-K 公告打情绪分（FinBERT 和 Qwen），先做事件研究看它有没有预测力，再把它作为特征加进第 1 步的 LightGBM，量出带来的提升。EDGAR 下载和时间对齐写成了通用接口，第 5 步（10-K）直接复用。

**结果一览**（开发期 2015-01 至 2024-10；保留集没碰）：

- **数据**：标普 500 共 75,855 份 8-K，4 份下载失败（3 份是 SEC 的 502/504，1 份索引页 404），解析出正文 75,851 份；其中业绩公告（Item 2.02）23,817 份。
- **打分**：FinBERT 给全部 8-K 打分；Qwen2.5-7B（4-bit NF4，qwen-v2）给业绩公告打分，原文版和匿名化版各 23,817 份。读取时按 accession 去重：Qwen 两版没有重复，FinBERT 原文版有 4 份公告重复（结果一致）。
- **T2**：acceptanceDateTime 是 UTC。随机 20 份公告的人工核对全部一致；FinBERT 和 Qwen 的特征都没有早于可用日出现。
- **T4**：Qwen 原文和匿名化分数的相关系数是 0.966，和第 0 天反应的秩相关是 0.124 对 0.122，没有看到模型靠认出公司得分。截止后的开发期只有 299 份公告，没法下结论（保留集的问题见 T4 一节）。
- **T5**：第 0 天的 Q5−Q1，Qwen 7B 是 +2.00%（按周聚类 t = 9.3），FinBERT 是 +1.16%（t = 2.5）。可交易的 CAR[1,5] 都不显著：Qwen −0.12%，FinBERT −0.22%。
- **T6**：加进第 1 步的 LightGBM，逐周 IC 只提高 0.001–0.002（t ≤ 1.3），和安慰剂（打乱的情绪）分不开；回测没有可靠的改善。

## 一条命令重跑

```bash
.venv/bin/python -m text.download_8k                 # T1：列公告 + 下载（要联网，约 8 小时，可中断再运行）
.venv/bin/python -m text.build_docs                  # 解析成正文表（离线）
# T3 打分在 Windows PC 上跑，见文末「打分在 Windows PC 上跑」（Mac 上只跑 Qwen 1.5B 的 60 份小样本）
.venv/bin/python -m text.score_llm2 --sample 60 --variants raw anon --batch-size 4 --token-budget 8192   # Qwen 1.5B 小样本（qwen-v2，Mac）
.venv/bin/python -m experiments.text_qwen2_check [--model Qwen/Qwen2.5-7B-Instruct]   # 自检：概率归一、valid_mass、分数分布、重复数（不看收益）
.venv/bin/python -m pytest tests/test_text_*.py      # 第 4 步的测试
.venv/bin/python -m experiments.text_run_all         # T2/T4/T5/T6 的全部结果表，只读缓存
```

结果表写到 `experiments/results/text_*.md` / `.json`，图写到 `experiments/figures/text_*.png`。原始文件、正文表、打分结果和模型权重都不进 git（`data/cache/` 和 `~/.cache/huggingface/`）。

## T1 数据：EDGAR 8-K（`edgar.py`、`download_8k.py`、`build_docs.py`）

- **SEC fair access**：每个请求都带 User-Agent（姓名 + 邮箱，写在不进 git 的 `text/sec_ua.local`，也可以用环境变量 `SEC_USER_AGENT`）。限速默认每秒 8 次（SEC 上限 10 次），用锁文件 `data/cache/edgar/.ratelimit` 在**进程之间**共享，第 4、5 步同时下载时合计也不超限。被限流（403/429）或 5xx 时指数退避重试。
- **公司 → CIK**：`company_tickers.json`。第 1 步的 503 个代码全部找到，对应 500 个 CIK（GOOGL/GOOG、FOXA/FOX、NWSA/NWS 各共用一个）。
- **公告列表**：`data.sec.gov/submissions/CIK##########.json`，包括 `filings.files` 里的分页（大公司 2015 年的公告在分页里）。只取 `form == "8-K"`（不含 8-K/A），filingDate ≥ 2015-01-01。
- **每份公告下载 3 个文件**：主文件（`primaryDocument`）、索引页 `{accession}-index.htm`（找 EX-99.1，同时记下页头的 `Accepted` 时间，T2 核对用）、EX-99.1（没有就用 EX-99）。原始文件 gzip 存在 `data/cache/edgar/www/Archives/...`，路径和 URL 一一对应；先写临时文件再改名，每份公告完成后写 `_done.json`，中断后再运行会跳过已完成的。
- **正文表**（`build_docs.py`）：HTML → 文本时去掉脚本、样式、隐藏的 inline XBRL 头、`display:none` 的内容，以及数字占比超过 35% 的表格（财务报表）。8-K 主文件只保留从第一个 Item 到签名前的部分，去掉 Item 9.01（附件清单）。

### 给第 5 步用的接口

```python
from text.edgar import EdgarClient, ticker_cik_map, list_filings, download_filing, bulk_download, read_document
from text.parse import html_to_text, extract_10k_item1
from text.align import align_filings

c = EdgarClient()                                              # UA 从 text/sec_ua.local 读
f = align_filings(list_filings(c, 320193, forms=("10-K",), start="2015-01-01"))   # 加 acceptance_et / available_date
d = download_filing(c, f.iloc[-1], doc_types=())               # 只下主文件，1 次请求；断点续传
item1 = extract_10k_item1(html_to_text(read_document(c, d["cik"], d["accession"], d["primary"])))
bulk_download(c, f, doc_types=(), workers=4)                   # 批量
```

`forms` 是精确匹配，要 10-K405、10-KT 或修订版就一起写上。`text.download_8k.sp500_ciks(client)` 给出成分股的 CIK。

## T2 时间对齐（`align.py`）

- **时区**：submissions 里的 `acceptanceDateTime`（如 `2026-11-09T21:30:40.000Z`）是 **UTC**。同一份公告的索引页写 `Accepted: 2026-11-09 16:30:40`，是美东时间（11 月 EST = UTC−5；7 月的公告差 4 小时，EDT）。先换算成 `America/New_York`（`zoneinfo` 处理夏令时），再取日期和时刻。真实数据上的验证：按 UTC 解读，美东 17:30 前接收的公告 99.99% 的日期等于 filingDate，17:30 后的只有 5.26%；如果当作美东时间，17:30 后的仍有 93.66% 相同，和 EDGAR「17:30 以后记为下一个工作日」的规定矛盾（详见 T2 结果）。
- **可用日**（保守规则）：接收时间所在的美东日期之后的第一个交易日，在那天**收盘**时可用。盘前接收的公告也要等到下一个交易日收盘，放弃当天的信息。周末和节假日顺延，交易日历用价格缓存里 SPY 的日期。
- **反应日（第 0 天）**：第一个收盘（16:00）晚于接收时间的交易日。只在事件研究里用。
- 测试（`tests/test_text_align.py`）：盘前、盘中、16:00 整、盘后、周五晚、周六、节假日前、夏令时开始和结束、UTC 跨日；随机生成 2,000 多个时间点，检查可用日收盘一定晚于接收时间。

**T2 结果**（`experiments/results/text_t2_alignment.md`）：

- **时区**：按「UTC 换算成美东」解读，美东 17:30 前接收的公告有 99.99% 接收日期 = filingDate，17:30 后的只有 5.26%，符合 EDGAR 的规定（17:30 以后记为下一个工作日）。如果当作美东墙上时间，17:30 后的公告有 93.66% 日期相同，说明这种解读是错的。
- **接收日到可用日的间隔**：1 天 63,198 份，3 天 10,873 份（周五接收），4 天 1,521 份，2 天 240 份（节假日）。
- **随机 20 份（种子 42）的人工核对**：逐份把 UTC 时间换算成美东，和索引页的 Accepted 时间对照，再按交易日历推出反应日和可用日，20 份全部一致。例如：STZ 周五 16:15 盘后接收，反应日和可用日都是下周一；WFC 周五 15:04 盘中接收，反应日是当天，可用日顺延到下周一；COR、PPG 都是周五 16:0x 接收，可用日是下周一；夏令时和冬令时的公告（EDT / EST）都换算对了。
- **特征不早于可用日出现**：FinBERT 和 qwen-v2 原文版各随机抽 20 份公告，逐份去掉后重算特征（半衰期 20）。可用日之前全部股票的特征都不变，可用日当天该股票的特征发生了变化，两个模型都通过。

## T3 打分（`score_finbert.py`、`score_llm2.py`、`store.py`）

**模型 A：FinBERT**（`ProsusAI/finbert`，修订号 `0bc2ac10dd`）。送进模型的文本是 EX-99.1 在前、8-K Item 部分在后，按句切分（会把被硬换行切开的行接回去），去掉不到 5 个词的句子、数字占比超过 40% 的句子和法律套话（前瞻性声明、"shall not be deemed filed"、"incorporated by reference" 等，每份新闻稿都有，只会稀释情绪）。每篇最多 200 句，每句最多 128 个 token。整篇分数 = 正面概率均值 − 负面概率均值。Mac 上用 MPS + fp16：和 CPU fp32 相比，概率最大差 0.0035、平均差 0.0003，速度约每秒 400 句（CPU 每秒 37 句），一篇业绩新闻稿约 0.35 秒。

**模型 B：Qwen 指令模型，第 2 版 `qwen-v2`（`score_llm2.py`，T4–T6 用这一版）**。v1 让模型直接写 −1 到 1 的数字，分数扎堆在几个整数附近，还要生成几十个 token。v2 在任何 v2 打分之前定下了下面的设计，之后不根据收益结果改：

- **每个字段只答一个 token，读下一个 token 的概率**。助手回答的格式固定，代码逐个字段喂进去，每个字段的位置上只在允许的标签之间做 softmax，所以不存在解析失败。之后按概率最大的标签接着问下一个字段，相当于受约束的贪心解码（temperature 0）。先问事实，最后问语气和整体判断：

  | 字段 | 允许的标签 | 保存的量 |
  |---|---|---|
  | `revenue` | up / down / flat / none | 4 个概率、标签、`revenue_score` = P(up) − P(down) |
  | `profit`（净利润或 EPS） | up / down / flat / none | 同上，`profit_score` |
  | `expectations`（是否说了超出 / 低于 / 符合预期、市场共识或公司之前的指引） | beat / miss / inline / none | 4 个概率、标签、`expectations_score` = P(beat) − P(miss) |
  | `guidance` | raised / lowered / maintained / none | 4 个概率、标签、`guidance_score` = P(raised) − P(lowered) |
  | `one_off`（重大一次性项目：减值、重组费用、诉讼和解、出售损益、一次性税项） | yes / no / none（none 同 no） | `one_off_p_yes`、标签 |
  | `outlook`（管理层对后市的语气） | 1–7（1 = 很悲观，4 = 中性或没说，7 = 很乐观） | 7 档概率、期望值、`outlook_score` = (E − 4) / 3、归一化熵 |
  | `tone`（整体对股东是好是坏） | 1–7（1 = 很负面，4 = 中性或纯行政事项，7 = 很正面） | 同上；**`sentiment` = `tone_score`** 是整篇的主分数 |

  对应 −3 到 +3 的 7 档，期望值缩放到 [−1, 1]；归一化熵 = H / ln 7，0 = 完全确定，1 = 均匀分布，用作不确定度。`valid_mass` 记录模型在整张词表上分给允许标签的概率（各字段取最小值），用来检查模型是不是真的在按格式回答。指引没有分幅度档位：那需要多一个字段，而且新闻稿里很少直接写幅度。v1 的事件类型去掉了，因为 Qwen 只给业绩公告打分，事件类型几乎都是 earnings。
- **一次 prefill + 7 个很短的增量步**：整段提示词只做一次前向，之后每个字段只喂 1 个标签 token 和 3–4 个字段名 token，复用 KV cache，只算最后一个位置的 logits（`logits_to_keep=1`）。耗时几乎全在 prefill 上，比 v1 生成 JSON 少了几十次解码。测试 `test_forward_batch_matches_unbatched` 用一个很小的随机 Qwen2 检查：左侧 padding 的一批和逐条单独算，结果一致。
- **切段**和 v1 一样：每段 1,500 个 token，最多 2 段，每段单独问；整篇的各字段概率 = 各段概率按段长加权平均。
- **按长度分批**：所有段按 token 长度从长到短排序，按 `--batch-size`（每批最多几段）和 `--token-budget`（条数 × 最长长度的上限）凑批，减少 padding；CUDA 显存不足时对半拆开重试。每 200 份公告写一个分块，中断后重跑会从断点接着跑。
- 原文和匿名化两版的提示词、切段、分批设置完全一样；版本号 `qwen-v2`，PC 上量化后是 `qwen-v2-nf4`；提示词全文、字段定义、标签 token id 和全部设置写进 `meta.json`。

**Mac 上的自检**（Qwen2.5-1.5B，60 份业绩公告，原文 + 匿名化；`experiments/text_qwen2_check.py`，不看任何收益，结果见 `experiments/results/text_qwen2_check_Qwen_Qwen2.5_1.5B_Instruct.md`）：

- 60/60 份都有分数；各字段概率和与 1 的偏差 ≤ 1.2e−7。
- `one_off` 起初只允许 yes / no，模型常答 none，valid_mass 中位数只有 0.68。改成允许 yes / no / none（none 同 no）以后，中位数 0.94，5% 分位 0.59。这次修改只看了格式，没看收益。
- 分数不再扎堆：60 份的 `tone_score` 有 51 个不同取值，但 1.5B 给出的范围很窄（−0.09 到 0.12，概率最大的档位几乎都是 4）。`revenue_score`、`profit_score` 分得开（−0.78 到 1.00）。7B 的分布要等 PC 结果出来再看。
- 原文和匿名化两版的相关系数：`tone_score` 0.98，`outlook_score` 0.92，`revenue_score`、`profit_score`、`guidance_score` 都在 0.99 以上。
- Mac MPS 上约 4.1 秒/份（v1 是 5.2 秒/份）。

**PC 上 7B（4-bit）的全量结果**（`experiments/text_qwen2_check.py --model Qwen/Qwen2.5-7B-Instruct`，同样不看收益，报告在 `experiments/results/text_qwen2_check_Qwen_Qwen2.5_7B_Instruct.md`）：

- 原文、匿名化两版各 23,817 份业绩公告，全部有分数；重复 0 行，结果不一致 0 份。各字段概率和与 1 的偏差 ≤ 1.6e−7。
- valid_mass 中位数 0.998，5% 分位 0.985（1.5B 是 0.94 / 0.59）。
- 分布：`tone_score` 有 1,472 个不同取值，5%–95% 分位是 −0.21 到 0.67，中位数 0.45（新闻稿整体偏正面，T6 去中心化正是为此）。概率最大的语气档位：6 档 11,710 份、5 档 6,946、4 档 2,943、3 档 1,840、2 档及以下 325、7 档 53。`expectations` 标签：beat 10,097、none 9,018、inline 3,792、miss 910。`guidance`：maintained 12,657、none 7,706、raised 2,983、lowered 471。
- 原文 vs 匿名化：`tone_score` 相关系数 0.965，平均绝对差 0.036；`outlook_score` 0.977；`revenue_score` 0.977；`profit_score` 0.972；`expectations_score` 0.957；`guidance_score` 0.988。标签一致率：指引 92.8%、是否超预期 89.3%、语气档位 86.1%。
- meta.json：两版的模型、修订号（a09a35458c）、量化（nf4）、提示词全文、字段定义完全一致；只有分批参数不同（原文版最多 32 段 / 32,768 token，匿名化版 32 段 / 8,192 token）。分批只影响速度，左侧 padding 和逐条计算的差异在 2e−4 以内（`tests/test_text_llm2.py`）。PC 上写出的 meta.json 是 GBK 编码（Windows 默认编码），`store.read_meta` 兼容读取，之后一律按 UTF-8 写。

**v1（`score_llm.py`，只留作记录，T4–T6 不用）**：贪心解码（`do_sample=False`，等价于 temperature 0），系统提示和用户提示的全文见 `score_llm.py`（版本 `qwen-v1`）。要求只输出 JSON：`sentiment`（−1 到 1）、`guidance`（raised / lowered / maintained / not_mentioned，比文档的三类多了「维持」，因为重申指引很常见）、`event_type`（earnings、guidance、management_change、merger_acquisition、financing、dividend_buyback、legal_regulatory、restructuring、shareholder_vote、other）。长文件按 1,500 个 token 切段，最多 2 段（见文末），逐段打分后汇总：情绪按段长加权平均；只要有一段说上调（且没有一段说下调）就算上调，下调同理；事件类型取第一段的。回复先按 JSON 解析，失败时用正则逐个字段提取，`parse_ok_frac` 记录每篇有多少段解析成功。

**存储**：每个版本（模型名 × 修订号 × 打分规则或提示词版本 × 原文/匿名）一个目录 `data/cache/text_scores/{模型}__{修订号}__{版本}__{raw|anon}/`。`meta.json` 里存提示词全文和参数，每批结果追加成一个新的 `part-*.parquet`，已有的文件从不改写。同一版本下提示词不一致时直接报错，必须换版本号。已经打过分的公告会跳过，可以随时中断。读取时（`load_version`）按 accession 去重，每份只留最早打分的一行；`duplicate_report` 报告重复行数和其中结果不一致的份数。重复有两种来源：同一份公告挂在两个 CIK 下（FinBERT 原文版有 4 份公告共 12 行重复，结果一致），或者 PC 上同时开着两个运行、往同一个目录写了分块。

**打分结果**：FinBERT 全部 8-K 75,847 份（去重后），其中 1,041 份没有可用的句子（只有附件清单或套话），没有分数；整篇分数均值 +0.064，标准差 0.125。FinBERT 匿名化版只打了业绩公告（23,817 份），均值 +0.073。Qwen 7B 的结果见上面的「PC 上 7B 的全量结果」。

## T4 「模型知道未来」（`config.py`、`anonymize.py`）

**截止日期**（`text/config.py` 的 `MODEL_CUTOFFS`）：官方模型卡都没有写确切的知识截止日期，所以每个模型记两个日期：能查到的估计（`cutoff`）和保守上限（`cutoff_max`，取模型或论文的发布日，训练数据不可能晚于它）。「截止后」一律按保守上限划分。

| 模型 | 估计截止 | 保守上限 | 依据 |
|---|---|---|---|
| ProsusAI/finbert | 2018-10-11 | 2019-08-27 | BERT-base 预训练语料在 BERT 发布前；FinBERT 用路透 TRC2（2008–2010）继续预训练，用 Financial PhraseBank 微调；论文 arXiv:1908.10063 |
| Qwen2.5-1.5B / 3B / 7B-Instruct | 2024-06-30 | 2024-09-19 | 发布日 2024-09-19；模型卡和技术报告没写，OpenRouter 等第三方列表写 2024-06-30 |

**这里有一个和保留集规则的冲突**：Qwen2.5 截止后、保留集（2024-11-01）开始前的开发期只有 2024-09-19 至 2024-10-31 这 6 周（正好是三季报季，约 299 份业绩公告；保留集里有 4,343 份）。真正干净的「截止后」样本几乎都在保留集里。按第 1–4 步不碰保留集的规则，这里只用这 6 周，样本小、结论弱。PC 上的 Qwen 7B 会给全部业绩公告打分，包括保留集期间的，但分析脚本只读开发期。**决定（2026-11-20）：不为 T4 打开保留集。** 截止后的对比留到项目收尾时，和其他部分一起在保留集上只跑一次。

**匿名化**：送进模型前，把公司名（SEC 登记名、曾用名、成分股表里的名字，以及去掉 Inc./Corp./Holdings 等后缀的简称，含所有格）换成 `Company A`，股票代码换成 `TICKER-A`（"A"、"ALL"、"ON" 这类常见英文词的代码，只替换 "NYSE: ALL" 和括号里的写法），带 ®/™ 的产品名依次换成 `Product 1`、`Product 2`…。**没有处理**的有：高管姓名、总部城市、交易对手名、日期和金额，所以模型仍可能从「2020 年第二季度、疫情」或「Cupertino」推断出公司。这只是部分匿名化。

**T4 结果**（开发期，`experiments/results/text_t4_lookahead.md`）：

| | FinBERT 全部 | FinBERT 截止前 | FinBERT 截止后 | Qwen 7B 全部 | Qwen 7B 截止前 | Qwen 7B 截止后 |
|---|---|---|---|---|---|---|
| 业绩公告数 | 19,466 | 9,037 | 10,429 | 19,468 | 19,169 | 299 |
| 原文 vs 匿名 相关系数 | 0.999 | 0.999 | 0.999 | 0.966 | 0.966 | 0.960 |
| 平均差（原文 − 匿名） | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.003 |
| 第 0 天秩相关：原文 / 匿名 | 0.075 / 0.075 | 0.073 / 0.073 | 0.075 / 0.075 | 0.124 / 0.122 | 0.124 / 0.123 | 0.090 / 0.105 |
| CAR[1,5] 秩相关：原文 / 匿名 | −0.009 / −0.009 | −0.018 / −0.018 | −0.003 / −0.004 | 0.014 / 0.012 | 0.013 / 0.011 | 0.176 / 0.172 |

Qwen 7B 的标签一致率（原文 vs 匿名）：指引 92.7%，是否超预期 89.2%，语气档位 85.8%。

解读：

- **FinBERT** 几乎不受匿名化影响（相关系数 0.999），截止前后的反应也一样。它是句子级分类器，不会认公司。
- **Qwen 7B** 截止前的原文分数和第 0 天反应的秩相关是 0.124，匿名化后是 0.123，几乎不变。如果模型靠记忆认出了公司和后来的股价，原文版应该明显更好，实际没有，所以没有看到「认出公司」的证据。
- 截止后只有 299 份（2024-09-19 至 10-31），这一列的数字噪声很大。CAR[1,5] 的 0.176 是 6 周、一个财报季的结果，99% 置信区间大约是 ±0.15，不能当作因子有效的证据。
- 匿名化只是部分的（见上文），日期和事件本身仍然在，所以这个对比只能排除「靠名字认公司」，排除不了「从日期和内容推断出是哪个季度」。

## T5 事件研究（`event_study.py`）

对每份公告，用开发期的复权收盘价（第 1 步的 `load_panel()`，读不到保留集）计算：

- **第 0 天**：反应日前一天收盘到反应日收盘的超额收益（个股 − SPY）。不能交易。
- **入场前累计**：反应日前一天收盘到可用日收盘。盘前公告比第 0 天多一天，盘后公告和第 0 天相同。
- **CAR[1,5]**：可用日收盘买入、持有 5 个交易日：(P[a+5]/P[a] − 1) − (SPY[a+5]/SPY[a] − 1)。这是能交易的部分。

按情绪分的全样本分位数分 5 组，报告各组平均值、Q5−Q1，以及两种 t 统计量：Welch（把公告当作独立样本）和按周聚类（同一周的公告先在组内平均，再对每周的 Q5−Q1 做 t 检验）。按周聚类考虑了财报季里公告扎堆、彼此相关的问题，更保守。业绩公告（Item 2.02）和其他 8-K 分开报告；每个模型都按截止日期前后分开。

**T5 结果**（开发期，`experiments/results/text_t5_event_study.md`，图 `experiments/figures/text_t5_event_study.png`）。Q5−Q1 和 t 值，括号里是按周聚类的 t：

| 情绪来源 | 样本 | 份数 | 第 0 天 | CAR[1,5]（可交易） |
|---|---|---|---|---|
| FinBERT | 业绩公告，全部 | 19,270 | +1.16%（2.54） | −0.22%（−0.65） |
| FinBERT | 业绩公告，截止前 / 后 | 9,000 / 10,270 | +1.14%（2.50）/ +1.21%（1.86） | −0.07%（0.40）/ −0.28%（−0.86） |
| FinBERT | 其他 8-K，全部 | 42,132 | +0.17%（3.47） | −0.12%（−2.18） |
| Qwen 7B 原文 | 业绩公告，全部 | 19,272 | +2.00%（9.28） | −0.12%（0.46） |
| Qwen 7B 匿名化 | 业绩公告，全部 | 19,272 | +1.90%（8.11） | −0.04%（0.66） |
| Qwen 7B 原文 | 业绩公告，截止后 | 145 | +3.87%（1.79） | +1.60%（1.65） |
| Qwen 7B 匿名化 | 业绩公告，截止后 | 145 | +3.36%（0.15） | +1.48%（2.27） |

（Qwen 只给业绩公告打了分，所以没有「其他 8-K」这一行。截止后的份数比 T4 少：10 月 25 日以后的公告在开发期内凑不满 5 天的收益。）

解读：

- **第 0 天**：两个模型都能分出公告当天的反应方向。Qwen 7B 的 Q5−Q1 是 FinBERT 的近两倍（2.0% 对 1.2%），按周聚类的 t 值是 9.3 对 2.5。匿名化后 Qwen 只降了一点（1.90%，t = 8.1），说明它主要读的是公告内容，不是靠认出公司。但第 0 天的收益交易不到。
- **CAR[1,5]（可交易的部分）**：没有一个来源在全样本上显著。FinBERT 在业绩公告上的 Q5−Q1 甚至略为负（−0.22%），在其他 8-K 上按周聚类 t = −2.18，略有反转的迹象。可以看出市场在可用日收盘前就把公告内容消化完了，至少大盘股是这样。
- Qwen 截止后的 +1.6% 只有 145 份、一个财报季，按周聚类只有约 5 周，不能当证据。
- **按截止日期分开**：FinBERT 截止前后的第 0 天差不多（1.14% 对 1.21%），没有看到「截止前表现更好」。Qwen 截止前几乎就是全样本，截止后的样本太小，没法比较。

## T6 作为选股因子（`features.py`）

1. **去中心化**：每篇的分数减去「过去 252 个交易日内（含当天）所有已可用公告」的平均分，只用当时已有的公告。新闻稿整体偏正面（FinBERT 平均分约 +0.08），不去中心化的话，「没有公告 = 0」会比一般的公告还差，不是中性。
2. **指数衰减加权和**：S_t = 0.5^(1/h) · S_{t−1} + 第 t 天可用的去中心化分数之和，半衰期 h = 10、20、60 个交易日。公告在可用日当天收盘时进入特征。
3. **横截面排名**：每天在第 1 步的股票池内排名到 (0, 1)。没有公告的股票 S = 0，落在中间，也就是中性。
4. 三列加到第 1 步的 8 个价格特征上（`ds.X.join(...)`），用 `pipeline.default_splits`、`models.LGBMModel`、`walk_forward_predict` 和同样的回测设定重跑。基准预测直接读第 1 步缓存的 `lgbm_ty5`。安慰剂：把分数在公告之间随机打乱，走同样的流程。
5. 评估期在运行前就定好了：全部 28 个测试期，另外单独报告 2018-01 以后的测试期。8-K 从 2015 年才开始，5 年的训练窗口里要有约 3 年的情绪数据，模型才有可能学会用它。

测试（`tests/test_text_features.py`）：未来数据测试（第 t 天之后可用的公告改成随机分数和随机股票，或者直接删掉，t 及以前的特征完全不变）；单份公告只在可用日当天及以后偏离中性；去中心化只用过去的数据；衰减一个半衰期正好减半。

**T6 结果**（开发期，划分、模型和回测设定都和第 1 步完全相同；保留集没碰）。三个情绪来源各跑一遍：FinBERT（全部 8-K，事先定好的主设定）、qwen-v2 原文版和匿名化版（只有业绩公告，分数 = `tone_score`）。报告在 `experiments/results/text_t6_lgbm.md`、`text_t6_lgbm__qwen_raw.md`、`text_t6_lgbm__qwen_anon.md`。

情绪特征单独的周度 IC（半衰期 10 天，511 周）：FinBERT −0.002（t = −0.54），Qwen 原文 0.009（t = 2.08），Qwen 匿名 0.008（t = 1.84）。半衰期 20、60 天的结果差不多。

全部 28 个测试期（2011-01 至 2024-10，720 周）：

| 模型 | IC 均值 | 逐周 IC 差（t） | 多空夏普 | 只做多夏普 | 只做多超额 |
|---|---|---|---|---|---|
| 第 1 步 LightGBM（8 个价格特征） | 0.010 | | 0.49 | 0.787 | 6.0% |
| + FinBERT 情绪 | 0.011 | +0.001（0.46） | 0.52 | 0.776 | 5.9% |
| + FinBERT 打乱（安慰剂） | 0.010 | −0.000（−0.14） | 0.58 | 0.789 | 6.4% |
| + Qwen 原文情绪 | 0.011 | +0.001（0.55） | 0.58 | 0.790 | 6.2% |
| + Qwen 原文打乱（安慰剂） | 0.009 | −0.001（−0.43） | 0.56 | 0.789 | 6.1% |
| + Qwen 匿名情绪 | 0.012 | +0.002（1.27） | 0.55 | 0.781 | 5.8% |
| + Qwen 匿名打乱（安慰剂） | 0.010 | +0.000（0.03） | 0.52 | 0.768 | 5.5% |

2018-01 以后的测试期（355 周）的逐周 IC 差：FinBERT +0.003（t = 1.64，安慰剂 +0.001，t = 0.81）；Qwen 原文 +0.002（t = 0.83，安慰剂 0.14）；Qwen 匿名 +0.002（t = 1.18，安慰剂 0.79）。

解读：

- **加进 LightGBM 没有显著提升**。三个来源的逐周 IC 差都在 +0.001 到 +0.003，t 值都不到 1.7。回测指标的变化和安慰剂一样大：FinBERT 打乱后的多空夏普（0.58）反而比真实情绪（0.52）高。所以这些差别是模型随机性带来的噪声，不是情绪信息。
- Qwen 的情绪单独有一点周度 IC（约 0.009，t ≈ 2），比 FinBERT 好，和 T5 里 Qwen 第 0 天分得更开一致。但这里一共试了 3 个来源 × 3 个半衰期，t ≈ 2 经不起多重检验；而且第 1 步的价格特征（尤其是短期反转和动量）已经部分包含了公告后的价格变化。
- 匿名化版和原文版的结果差不多（单独 IC 0.008 对 0.009），没有看到「认出公司」带来的提升。
- 非中性股票占比接近 100%：标普 500 的公司几乎每季度都发 8-K，指数衰减的和不会正好回到 0，所以几乎每只股票都有一个非中性的排名。这是设计如此，不是 bug。

**结论**：在标普 500 的周度选股里，8-K 情绪的信息基本在公告当天（第 0 天）就被价格消化了，可用日收盘以后能交易的部分（CAR[1,5]）不显著；加进第 1 步的 LightGBM 也没有可靠的提升。Qwen 7B 比 FinBERT 更能分出当天的反应方向，但这部分收益交易不到。

## 打分在 Windows PC 上跑（Mac → PC → Mac）

Mac（MacBook Air，没有独立 GPU）只负责下载和解析；FinBERT 全量和 Qwen 7B 都在用户的 Windows PC（RTX 5070 Ti，16 GB 显存）上跑。文件通过 PC 上共享的 `factor_share` 文件夹传递，Mac 上挂载为 `/Volumes/factor_share`。PC 不能 SSH，PC 上的命令由用户自己运行。

```
Mac：text/pc/mac_pipeline.sh（后台）
  1. 等 8-K 全部下载完 → text.build_docs 解析
  2. text/pc/make_package.sh 打包 → data/cache/pc_package/step4_package/
       code.zip（git archive HEAD）、inputs/docs_8k/*.parquet、inputs/filings_8k.parquet（不含原始 HTML）、
       run_on_pc.ps1、PC_README.md、MANIFEST.txt（大小 + SHA-256 + git 提交号）
  3. 每 3 分钟检查 /Volumes/factor_share 是否已挂载、可写（不会自己挂载，要输 PC 密码）→ 拷成 step4_package/
  4. Mac 上跑 Qwen 1.5B 小样本（qwen-v2，60 份，原文 + 匿名，调试流程用）
  5. 每 5 分钟检查 results/DONE_v2.json → 出现后把 results/text_scores/ 拷回 data/cache/text_scores/

PC：用户在 PowerShell 里运行（不需要管理员）
  cd <factor_share>\step4_package
  powershell -ExecutionPolicy Bypass -File .\run_on_pc.ps1
    nvidia-smi 检查（驱动 < 570 时提示更新：RTX 50 系列需要 CUDA 12.8）
    → uv 装 Python 3.11 + torch cu128 + bitsandbytes（都在 %LOCALAPPDATA%\factor_lab_pc）
    → 在 GPU 上实际算一次（检查 sm_120 内核和 4-bit 量化层）
    → finbert_all → finbert_anon_earn → qwen7b_v2_raw → qwen7b_v2_anon（每个阶段完成写 results\stage_*.done，
      已有 .done 的阶段跳过）
    → results\DONE_v2.json
  （第一次打的包跑的是 qwen-v1；用户中途停掉，换成 v2 的包重跑。FinBERT 两段已经完成，不重跑；
   v1 留下的部分结果在 ..._qwen-v1-nf4_... 目录，分析脚本不读。）
  进度：results\STATUS.txt、logs\run_on_pc_*.log（Mac 上随时可以看）。出错写 results\FAILED.txt；
  重新运行同一条命令即可续跑（完成的阶段和已打分的公告都会跳过）。

Mac：结果回来以后
  .venv/bin/python -m experiments.text_run_all     # T2/T4/T5/T6
```

**Qwen 7B 的量化**：bf16 权重约 15 GB，16 GB 显存放不下（还要留 KV cache）。这里用 bitsandbytes 4-bit NF4（双重量化，bf16 计算），约占 5.5 GB，transformers 原生支持，bitsandbytes 在 Windows 上有官方 wheel。8-bit（LLM.int8）也能放下，但生成慢好几倍。量化方式写进打分版本号（`qwen-v2-nf4`），不会和不量化的结果混在一起。显存不足时会自动把这一批对半拆开重试。

**每篇最多 2 段**（`LLM_MAX_CHUNKS = 2`，每段 1,500 个 token）：业绩新闻稿平均约 7,500 个 token，标题、摘要、管理层引语和指引基本都在前 3,000 个 token，后面多是财务表格和非 GAAP 调节。按 4 段上限，7B 跑原文 + 匿名两版要生成约 16 万次；改成 2 段后约 9 万次。这个改动是在任何 Qwen 打分之前定下的。

**实际用时**（5070 Ti）：FinBERT 全部 8-K 33.6 分钟（约每秒 2,630 句），FinBERT 匿名化版 12.9 分钟。Qwen 7B 4-bit 的 qwen-v1 实测约 0.9 秒/份（批量 16，含生成）。qwen-v2 不生成文字，但提示词从 209 个 token 增加到 411 个；Mac 上 1.5B 的 v2 比 v1 快约 25%。按此估计每个变体 4–6 小时（23,817 份，约 4.7 万段，6,900 万正文 token）。**实测**（按各分块的 `scored_at`）：原文版 2026-11-19 14:29 至 22:10，7 小时 41 分；匿名化版 22:17 至 11-20 05:57，7 小时 40 分；约 1.16 秒/份，中间没有超过 10 分钟的停顿。比估计慢。可能的原因：原文版那次运行用的是没有显存上限的旧包，任务管理器截图显示显存溢出到了共享内存；匿名化版改用 8,192 token 的预算，每批更小。两者各自有多大影响没有单独测。PC 最后没写 `stage_qwen7b_v2_anon.done` 和 `DONE_v2.json`（日志停在 05:30，窗口可能被点进了选择模式，或者 PC 睡眠了），但两版的分块都已完整，在 Mac 上按 accession 核对过，直接拷回。
