"""第 4 步（8-K 情绪因子）和第 5 步（10-K 关联网络）的参数。

根目录的 ``config.py`` 是第 1 步的公共参数，这里不改它，只在需要时引用。
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

import config as base

TEXT_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# EDGAR
# ----------------------------------------------------------------------------
EDGAR_CACHE = base.CACHE_DIR / "edgar"            # 原始文件缓存（不进 git）
EDGAR_START = "2015-01-01"                         # 取这天及以后的公告
# SEC fair access：上限每秒 10 次，这里留余量
MAX_REQUESTS_PER_SEC = 8.0
# User-Agent 写在不进 git 的本地文件里（一行：姓名 邮箱），或者用环境变量 SEC_USER_AGENT
UA_FILE = TEXT_DIR / "sec_ua.local"
FILINGS_TABLE = EDGAR_CACHE / "filings_8k.parquet"   # 8-K 元数据 + 下载状态
DOCS_TABLE = EDGAR_CACHE / "docs_8k.parquet"          # 解析后的正文和 EX-99.1

# acceptanceDateTime 是 UTC（带 Z），换算成美东时间后再取日期（见 align.py 的说明）
EASTERN = "America/New_York"
MARKET_CLOSE = "16:00"

# ----------------------------------------------------------------------------
# 打分
# ----------------------------------------------------------------------------
# 打分结果（不进 git），每个版本一个目录；环境变量 TEXT_SCORES_DIR 可以改到别处（测试用）
SCORES_DIR = Path(os.environ.get("TEXT_SCORES_DIR", base.CACHE_DIR / "text_scores"))
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_MAX_SENTENCES = 200      # 每篇最多打分的句子数（按出现顺序），记录在版本号里
FINBERT_MAX_TOKENS = 128         # 每句截断长度
QWEN_MAC_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"     # Mac 上调试用
QWEN_DESKTOP_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # 台式机全量
LLM_CHUNK_TOKENS = 1500          # 长文件按这个长度（token）切段，逐段打分再汇总
LLM_MAX_CHUNKS = 2               # 每篇最多送几段：新闻稿的标题、摘要、引语和指引基本在前 3,000 个 token，后面多是表格和非 GAAP 调节
LLM_MAX_NEW_TOKENS = 96

# ----------------------------------------------------------------------------
# T4：模型训练数据的截止日期
# ----------------------------------------------------------------------------
# 官方模型卡都没有写确切的知识截止日期，所以每个模型记两个日期：
#   cutoff     —— 能查到的最可信的估计
#   cutoff_max —— 保守上限（模型发布日期，训练数据不可能晚于它）
# 「截止日期之后」的结果按 cutoff_max 算，更保守。
MODEL_CUTOFFS = {
    # BERT-base 的预训练语料（Wikipedia + BookCorpus）在 2018 年 10 月 BERT 发布前；
    # FinBERT 再用 TRC2-financial（路透 2008–2010）继续预训练，用 Financial PhraseBank
    # （2004–2013 年的新闻句子）微调。论文 arXiv:1908.10063 发布于 2019-08-27。
    "ProsusAI/finbert": dict(cutoff=pd.Timestamp("2018-10-11"),
                             cutoff_max=pd.Timestamp("2019-08-27"),
                             source="BERT 发布日 / FinBERT 论文 arXiv:1908.10063"),
    # Qwen2.5 系列 2024-09-19 发布；模型卡和技术报告（arXiv:2412.15115）没有写截止日期，
    # OpenRouter 等第三方列表写的是 2024-06-30。
    "Qwen/Qwen2.5-1.5B-Instruct": dict(cutoff=pd.Timestamp("2024-06-30"),
                                       cutoff_max=pd.Timestamp("2024-09-19"),
                                       source="第三方列表 2024-06-30 / 发布日 2024-09-19"),
    "Qwen/Qwen2.5-3B-Instruct": dict(cutoff=pd.Timestamp("2024-06-30"),
                                     cutoff_max=pd.Timestamp("2024-09-19"),
                                     source="第三方列表 2024-06-30 / 发布日 2024-09-19"),
    "Qwen/Qwen2.5-7B-Instruct": dict(cutoff=pd.Timestamp("2024-06-30"),
                                     cutoff_max=pd.Timestamp("2024-09-19"),
                                     source="第三方列表 2024-06-30 / 发布日 2024-09-19"),
}

# ----------------------------------------------------------------------------
# T5 / T6
# ----------------------------------------------------------------------------
EVENT_WINDOW = 5                  # 可用日之后第 1..5 个交易日
N_GROUPS = 5                      # 按情绪分分 5 组
HALF_LIVES = (10, 20, 60)         # 情绪特征的半衰期（交易日）
CENTER_WINDOW = 252               # 打分去中心化用的回看窗口（交易日，只用过去的公告）
