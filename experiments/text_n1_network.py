"""N1：10-K 业务描述 → 公司关联网络的检查（开发期，保留集不碰）。

    .venv/bin/python -m experiments.text_n1_network [--no-index]

内容（运行前定好）：

1. 数据：每年的 10-K 份数、Item 1 抽取方法（main / whole_doc / fail）、词数；
2. 时间对齐：acceptanceDateTime 的时区解读检查（同第 4 步 T2）、接收 → 可用的间隔分布；
   随机 10 份（种子 42）把 UTC 接收时间换算成美东，和索引页的 ``Accepted`` 逐份对照（要联网，10 次请求，之后读缓存）；
3. 年度网络：每年前 10 近邻里同 GICS 子行业 / 同板块的比例，和随机的期望值比；随机向量网络作为实测的随机对照；
   相邻两年近邻的重合度；
4. 抽查：2023 年的网络里随机 10 家公司（种子 42）的前 10 近邻；另列出跨板块的最相似公司对。

GICS 用第 1 步的成分股快照（``data.universe.load_constituents``，2026-11 的分类）。
只用可用日 < HOLDOUT_START 的年报。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from data.universe import load_constituents
from experiments.common import fmt_table, save
from text import network_config as ncfg
from text.align import check_acceptance_timezone
from text.network_embed import load_vectors, version_name
from text.network_features import cik_tickers
from text.network_graph import annual_network, random_vectors

SPOT_YEAR = 2023


def cik_info(adj_cols) -> pd.DataFrame:
    """cik → 代表代码、公司名、GICS 板块和子行业。"""
    tk = pd.read_parquet(ncfg.TENK_TABLE)
    fake_adj = pd.DataFrame(1.0, index=[0], columns=adj_cols)
    rep, _ = cik_tickers(tk, fake_adj)
    cons = load_constituents().set_index("ticker")
    out = pd.DataFrame({"ticker": rep})
    out["name"] = out["ticker"].map(cons["name"])
    out["sector"] = out["ticker"].map(cons["sector"])
    out["sub_industry"] = out["ticker"].map(cons["sub_industry"])
    return out


def same_share(net: pd.DataFrame, info: pd.DataFrame) -> dict:
    """前 k 近邻里同子行业 / 同板块的比例，以及随机抽 k 家的期望比例。"""
    n = net.merge(info[["sector", "sub_industry"]], left_on="cik", right_index=True) \
           .merge(info[["sector", "sub_industry"]].add_prefix("n_"), left_on="nbr", right_index=True)
    firms = info.loc[info.index.isin(net["cik"].unique())]
    N = len(firms)
    sub_cnt = firms["sub_industry"].map(firms["sub_industry"].value_counts())
    sec_cnt = firms["sector"].map(firms["sector"].value_counts())
    return {"公司数": N,
            "同子行业比例": float((n["sub_industry"] == n["n_sub_industry"]).mean()),
            "同子行业随机期望": float(((sub_cnt - 1) / (N - 1)).mean()),
            "同板块比例": float((n["sector"] == n["n_sector"]).mean()),
            "同板块随机期望": float(((sec_cnt - 1) / (N - 1)).mean()),
            "第1近邻相似度": float(net.loc[net["rank"] == 1, "sim"].mean()),
            "第10近邻相似度": float(net.loc[net["rank"] == ncfg.TOP_K, "sim"].mean())}


def index_check(idx: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    from text.edgar import EdgarClient, filing_index

    c = EdgarClient()
    s = idx.sample(n, random_state=config.SEED)
    rows = []
    for r in s.itertuples():
        _, head = filing_index(c, r.cik, r.accession)
        acc_page = pd.Timestamp(head.get("Accepted"))
        rows.append({"公司": r.company[:28], "acceptanceDateTime(UTC)": r.acceptance_raw,
                     "换算成美东": r.acceptance_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
                     "索引页 Accepted": str(acc_page), "一致": acc_page == r.acceptance_et.tz_localize(None),
                     "可用日": r.available_date.date(), "星期": r.acceptance_et.strftime("%a")})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-index", action="store_true", help="不联网核对索引页的 Accepted 时间")
    args = ap.parse_args(argv)

    tk = pd.read_parquet(ncfg.TENK_TABLE)
    tk = tk[tk["available_date"] < config.HOLDOUT_START]
    docs = pd.read_parquet(ncfg.TENK_DOCS, columns=["accession", "filing_date", "method", "n_words", "available_date"])
    docs = docs[docs["available_date"] < config.HOLDOUT_START]
    idx, vec = load_vectors()
    from data.loader import load_panel
    panel = load_panel()
    info = cik_info(panel.adj_close.columns)

    lines = [f"# N1 10-K 业务描述 → 公司关联网络（开发期）", "",
             f"向量版本 `{version_name()}`（{ncfg.EMBED_MODEL}，修订 `{ncfg.EMBED_REVISION}`），"
             f"每段 {ncfg.CHUNK_WORDS} 词、最多 {ncfg.MAX_CHUNKS} 段，段向量平均后归一化；每家公司保留前 {ncfg.TOP_K} 近邻。", ""]
    data = {}

    # 1. 数据
    yr = docs["filing_date"].str[:4]
    tab = pd.crosstab(yr, docs["method"])
    tab["合计"] = tab.sum(axis=1)
    tab["Item1 词数中位数"] = docs.groupby(yr)["n_words"].median().round(0)
    tab.index.name = "提交年份"
    tot = docs["method"].value_counts()
    lines += ["## 1. 数据", "",
              f"开发期 10-K 共 {len(tk):,} 份（{tk['cik'].nunique()} 家公司），下载成功并解析 {len(docs):,} 份。"
              f"Item 1 抽取：找到标题 {tot.get('main', 0):,} 份，退回整份文件 {tot.get('whole_doc', 0):,} 份，"
              f"失败 {tot.get('fail', 0) + tot.get('missing', 0):,} 份。有向量的 {len(idx):,} 份。", "",
              fmt_table(tab.astype(float), digits=0), ""]
    data["methods"] = tot.to_dict()

    # 2. 时间对齐
    tz = check_acceptance_timezone(tk)
    gap = (tk["available_date"] - tk["acceptance_et"].dt.tz_localize(None).dt.normalize()).dt.days.value_counts().sort_index()
    lines += ["## 2. 时间对齐（规则同第 4 步 T2：接收时间所在美东日期之后的第一个交易日收盘可用）", "",
              f"- 时区检查：按 UTC 换算成美东，17:30 前接收的 10-K 接收日 = filingDate 的比例 "
              f"{100 * tz['utc_same_day_before_1730']:.2f}%，17:30 后 {100 * tz['utc_same_day_after_1730']:.2f}%"
              f"（共 {tz['utc_n_after_1730']} 份）；如果误当作美东时间，17:30 后的比例是 {100 * tz['if_eastern_same_day_after_1730']:.2f}%。",
              f"- 接收日 → 可用日的间隔（天）：{gap.to_dict()}", ""]
    data["timezone"] = tz
    if not args.no_index:
        chk = index_check(tk)
        lines += [f"随机 10 份（种子 {config.SEED}）与索引页对照：{int(chk['一致'].sum())}/10 一致。", "",
                  fmt_table(chk.set_index("公司")), ""]
        data["index_check"] = chk.astype(str).to_dict("records")

    # 3. 年度网络
    years = sorted(pd.to_datetime(idx["filing_date"]).dt.year.unique())
    rvec = random_vectors(len(vec), vec.shape[1], config.SEED)
    rows, prev = [], None
    for y in years:
        net = annual_network(idx, vec, y)
        if net["cik"].nunique() < 50:
            continue
        r = {"年份": str(y), **same_share(net, info)}
        r["随机网络同子行业"] = same_share(annual_network(idx, rvec, y), info)["同子行业比例"]
        cur = net.groupby("cik")["nbr"].apply(set)
        if prev is not None:
            common = cur.index.intersection(prev.index)
            r["与上年近邻重合"] = float(np.mean([len(cur[c] & prev[c]) / ncfg.TOP_K for c in common]))
        prev = cur
        rows.append(r)
    yt = pd.DataFrame(rows).set_index("年份")
    yt["同子行业 / 随机"] = yt["同子行业比例"] / yt["同子行业随机期望"]
    pct = ("同子行业比例", "同子行业随机期望", "随机网络同子行业", "同板块比例", "同板块随机期望", "与上年近邻重合")
    lines += ["## 3. 年度网络：前 10 近邻里同 GICS 行业的比例", "",
              "「随机期望」= 从当年其他公司里随机抽 10 家，同子行业 / 同板块的期望比例；「随机网络」= 把每份年报的向量换成随机方向后实测的比例。"
              "2024 年只有 11 月以前提交的年报。", "",
              fmt_table(yt[["公司数", "同子行业比例", "同子行业随机期望", "随机网络同子行业", "同子行业 / 随机",
                            "同板块比例", "同板块随机期望", "第1近邻相似度", "第10近邻相似度", "与上年近邻重合"]],
                        pct_cols=pct), ""]
    data["annual"] = yt.to_dict()
    ny = pd.to_datetime(idx["filing_date"]).dt.year
    net_all = pd.concat([annual_network(idx, vec, y).assign(year=y) for y in years if (ny == y).sum() >= 50])
    m = net_all.merge(info[["sub_industry"]], left_on="cik", right_index=True) \
               .merge(info[["sub_industry"]].add_prefix("n_"), left_on="nbr", right_index=True)
    by_rank = m.assign(same=m["sub_industry"] == m["n_sub_industry"]).groupby("rank")["same"].mean()
    lines += ["按近邻名次（全部年份合计）的同子行业比例：" +
              "，".join(f"第{k}名 {100 * v:.0f}%" for k, v in by_rank.items()), ""]

    # 4. 抽查
    net = annual_network(idx, vec, SPOT_YEAR)
    firms = np.sort(net["cik"].unique())
    pick = pd.Series(firms).sample(10, random_state=config.SEED).to_numpy()
    spot = []
    for c in pick:
        nb = net[net["cik"] == c]
        same = (info.loc[nb["nbr"], "sub_industry"].to_numpy() == info.loc[c, "sub_industry"])
        same_sec = (info.loc[nb["nbr"], "sector"].to_numpy() == info.loc[c, "sector"])
        spot.append({"公司": f"{info.loc[c, 'ticker']} {info.loc[c, 'name']}", "GICS 子行业": info.loc[c, "sub_industry"],
                     "同子行业": f"{int(same.sum())}/10", "同板块": f"{int(same_sec.sum())}/10",
                     "前 10 近邻（相似度）": "，".join(
                         f"{info.loc[n, 'ticker']}{'' if s else '*'}({sim:.2f})"
                         for n, sim, s in zip(nb["nbr"], nb["sim"], same_sec))})
    sp = pd.DataFrame(spot).set_index("公司")
    lines += [f"## 4. 抽查：{SPOT_YEAR} 年网络里随机 10 家公司（种子 {config.SEED}）", "",
              "近邻后面带 * 的是不同 GICS 板块的公司。", "", fmt_table(sp), ""]
    data["spot"] = sp.to_dict("index")

    x = net.merge(info[["ticker", "sector", "sub_industry"]], left_on="cik", right_index=True) \
           .merge(info[["ticker", "sector", "sub_industry"]].add_prefix("n_"), left_on="nbr", right_index=True)
    x = x[(x["sector"] != x["n_sector"]) & (x["cik"] < x["nbr"])].sort_values("sim", ascending=False).head(12)
    cross = x.assign(对=lambda d: d["ticker"] + " — " + d["n_ticker"],
                     子行业=lambda d: d["sub_industry"] + " / " + d["n_sub_industry"])[["对", "子行业", "sim"]]
    lines += [f"{SPOT_YEAR} 年互为前 10 近邻、但 GICS 板块不同的最相似公司对（文本关联「多出来」的部分长什么样）：", "",
              fmt_table(cross.set_index("对").rename(columns={"sim": "相似度"})), ""]
    save("text_n1_network", "\n".join(lines), data)


if __name__ == "__main__":
    main()
