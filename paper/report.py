"""模拟盘报告 ``paper/REPORT.md``、净值表 ``paper/nav.csv`` 和图 ``paper/figures/nav.png``。

只读两本账（和行情缓存，用来算每期的 IC），不改任何记录。手动重新生成：

    .venv/bin/python -m paper.report
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from paper import frozen, tradingcal

ANN = 252
NAMES = frozen.LINES
OPEN_NAMES = {"main": "主策略（次日开盘成交）", "v2": "变体 2（次日开盘成交）", "spy_vt": "SPY + 波动率目标（次日开盘成交）"}
# 参考数字（收尾保留集，只用已入指数的股票，experiments/results/capstone_holdout_daily_pit.csv 的日收益）
REF_TE = {"spy": 0.112, "spy_vt": 0.088}
REF_IC_STD = 0.168     # 开发期周度 IC 的标准差（IC 均值 0.010、t 1.60、720 周反推）
REF_IC_MEAN = 0.010
COLORS = {"main": "#2a78d6", "v2": "#eb6834", "spy": "#1baf7a", "spy_vt": "#eda100"}


def _pct(x, d=1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _num(x, d=2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def stats(r: pd.Series) -> dict:
    r = pd.Series(r, dtype=float).iloc[1:]   # 第一天是建仓日，收益记 0，不算
    n = len(r)
    eq = (1 + r).cumprod()
    cum = float(eq.iloc[-1] - 1) if n else 0.0
    years = n / ANN
    sd = r.std(ddof=1) if n > 1 else np.nan
    sharpe = float(r.mean() / sd * np.sqrt(ANN)) if n > 1 and sd > 0 else np.nan
    peak = np.maximum(eq.cummax(), 1.0) if n else pd.Series(dtype=float)
    mdd = float((eq / peak - 1).min()) if n else 0.0
    ann = float((1 + cum) ** (1 / years) - 1) if years >= 0.25 else np.nan   # 不到 3 个月不年化
    return {"cum": cum, "ann": ann, "vol": float(sd * np.sqrt(ANN)) if n > 1 else np.nan,
            "sharpe": sharpe, "mdd": mdd, "n": n}


def sharpe_se(sr: float, years: float) -> float:
    """年化夏普的标准误（日收益独立同分布的近似，Lo 2002）：sqrt((1 + SR²/2) / 年数)。"""
    return float(np.sqrt((1 + sr ** 2 / 2) / years)) if years > 0 else np.nan


def _frames(drecs):
    idx = pd.DatetimeIndex([r["date"] for r in drecs])
    c = pd.DataFrame([r["close"]["ret"] for r in drecs], index=idx)
    o = pd.DataFrame([r["next_open"]["ret"] for r in drecs], index=idx)
    nc = pd.DataFrame([r["close"]["nav"] for r in drecs], index=idx)
    no = pd.DataFrame([r["next_open"]["nav"] for r in drecs], index=idx)
    late = pd.Series([bool(r["late"]) for r in drecs], index=idx)
    exp = pd.DataFrame([r["exposure"] for r in drecs], index=idx)
    return c, o, nc, no, late, exp


def rebalance_ic(recs, mkt) -> pd.DataFrame:
    """每个调仓日：账本里的预测和之后 5 个交易日（去均值）收益的 Spearman IC（数据够了才算）。"""
    rows = []
    if mkt is None:
        return pd.DataFrame(columns=["date", "ic", "n"])
    dates = mkt.dates
    for r in recs:
        d = pd.Timestamp(r["rebalance_date"])
        if d not in dates:
            continue
        i = dates.get_loc(d)
        if i + 5 >= len(dates):
            continue
        s = pd.Series(r["scores"], dtype=float)
        px = mkt.panel.adj_close.reindex(columns=s.index)
        fwd = (px.iloc[i + 5] / px.iloc[i] - 1).dropna()
        s = s.reindex(fwd.index)
        fwd = fwd - fwd.mean()
        if len(s) >= 20:
            rows.append({"date": d, "ic": float(s.rank().corr(fwd.rank())), "n": len(s)})
    return pd.DataFrame(rows)


def holding_periods(recs, c: pd.DataFrame) -> pd.DataFrame:
    """每个调仓记录持有期（调仓日之后到下一个调仓日）的收益，用来分开看准时和补跑的记录。"""
    rows = []
    for k, r in enumerate(recs):
        a = pd.Timestamp(r["rebalance_date"])
        b = pd.Timestamp(recs[k + 1]["rebalance_date"]) if k + 1 < len(recs) else c.index.max()
        seg = c[(c.index > a) & (c.index <= b)]
        if not len(seg):
            continue
        g = (1 + seg).prod() - 1
        rows.append({"date": a, "late": bool(r["late"]), "days": len(seg),
                     **{k2: float(g[k2]) for k2 in seg.columns}})
    return pd.DataFrame(rows)


def _figure(nc: pd.DataFrame, no: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=90)
    fig.patch.set_facecolor("#fcfcfb")
    labels = {"main": "Main (vol target 15%)", "v2": "Variant 2 (no vol target)", "spy": "SPY buy & hold",
              "spy_vt": "SPY + vol target 15%"}
    for k in ("main", "v2", "spy", "spy_vt"):
        ax.plot(nc.index, nc[k], color=COLORS[k], lw=1.8, label=labels[k] + " (close fill)")
    for k in ("main", "v2"):
        ax.plot(no.index, no[k], color=COLORS[k], lw=1.0, ls="--", label=labels[k] + " (next-open fill)")
    ax.axhline(1.0, color="#52514e", lw=0.6)
    ax.set_title(f"Paper trading, forward test from {nc.index[0].date()} (spec {frozen.FROZEN_SPEC_HASH})",
                 fontsize=10, loc="left")
    ax.set_ylabel("NAV")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _se_section(years_now: float) -> list[str]:
    L = ["## 这份样本多久之后才有统计意义", "",
         "前向样本越长，估计越准，但变准的速度只和**年数的平方根**成正比。下面是事先算好的粗略数字"
         "（日收益近似独立同分布）：", "",
         "| 跟踪时长 | 夏普的标准误（真实夏普 = 0） | 夏普的标准误（真实夏普 = 1） | 相对 SPY 年化超额的标准误 | 相对 SPY+波动率目标 | 调仓期 IC 均值的标准误 |",
         "|---|---|---|---|---|---|"]
    for lab, y in [("6 个月", 0.5), ("1 年", 1.0), ("2 年", 2.0), ("5 年", 5.0)]:
        n_reb = int(round(y * 26))
        L.append(f"| {lab} | ±{sharpe_se(0, y):.2f} | ±{sharpe_se(1, y):.2f} | ±{REF_TE['spy'] / np.sqrt(y) * 100:.1f}% "
                 f"| ±{REF_TE['spy_vt'] / np.sqrt(y) * 100:.1f}% | ±{REF_IC_STD / np.sqrt(n_reb):.3f}（{n_reb} 期） |")
    if years_now > 0:
        L.append(f"| **现在（{years_now:.2f} 年）** | ±{sharpe_se(0, years_now):.2f} | ±{sharpe_se(1, years_now):.2f} "
                 f"| ±{REF_TE['spy'] / np.sqrt(years_now) * 100:.1f}% | ±{REF_TE['spy_vt'] / np.sqrt(years_now) * 100:.1f}% | |")
    L += ["",
          f"- 超额的标准误 = 跟踪误差 ÷ √年数。跟踪误差用收尾保留集（只用已入指数的股票）的日收益算：主策略相对 SPY "
          f"约 {REF_TE['spy'] * 100:.0f}%，相对 SPY+波动率目标约 {REF_TE['spy_vt'] * 100:.0f}%。",
          f"- 年化超额要达到 2 倍标准误（大约 95% 置信），需要的年数 ≈ (2 × 跟踪误差 ÷ 超额)²：超额 3% 要 "
          f"{(2 * REF_TE['spy'] / 0.03) ** 2:.0f} 年，5% 要 {(2 * REF_TE['spy'] / 0.05) ** 2:.0f} 年，10% 要 "
          f"{(2 * REF_TE['spy'] / 0.10) ** 2:.1f} 年。",
          f"- 信号层面：开发期周度 IC 均值约 {REF_IC_MEAN:.3f}，标准差约 {REF_IC_STD:.2f}。每两周一个 IC，"
          f"要让 IC 均值 {REF_IC_MEAN:.3f} 达到 t = 2，需要约 {(2 * REF_IC_STD / REF_IC_MEAN) ** 2:.0f} 期，"
          f"也就是约 {(2 * REF_IC_STD / REF_IC_MEAN) ** 2 / 26:.0f} 年。",
          "- 所以：半年到一年的前向样本**只能发现明显的问题**（比如夏普远低于开发期的 1.0 减 2 个标准误、"
          "回撤远大于开发期的 −22%、IC 持续为负），**不能证明策略有效**。"
          "看结果时先看「和开发期是否一致」，再看「是否跑赢」。", ""]
    return L


STAMP = "> 自动生成于"


def _write_if_changed(path: Path, text: str) -> bool:
    """只有除了生成时间那一行以外的内容变了才重写（避免每小时的空跑都产生一次提交）。"""
    strip = lambda t: "\n".join(x for x in t.splitlines() if not x.startswith(STAMP))  # noqa: E731
    if path.exists() and strip(path.read_text(encoding="utf-8")) == strip(text):
        return False
    path.write_text(text, encoding="utf-8")
    return True


def write_report(root, recs, drecs, mkt, now: dt.datetime, first, nav=None) -> None:
    root = Path(root)
    now_et = now.astimezone(tradingcal.ET)
    L = ["# 模拟盘（纸面交易）前向检验", "",
         f"{STAMP} {now_et:%Y-%m-%d %H:%M} 美东时间。", "",
         "**只记录，不下任何真实订单，不连接任何券商账户或交易接口。**", "",
         f"- 冻结的策略：`capstone/spec.py`，设定哈希 `{frozen.FROZEN_SPEC_HASH}`（每次运行前核对）；"
         f"前向检验规则哈希 `{frozen.PROTOCOL_HASH}`（`paper/frozen.py`）。",
         f"- 跟踪起点：第一个调仓日 **{first}** 收盘建仓（规则：{frozen.FORWARD_START} 当天或之后的第一个周末交易日）；"
         "之前的任何收益都不算。",
         "- 四条线：主策略（LightGBM 价格特征 · 前 10% 等权只做多 · 每两周调仓 · 波动率目标 15%）、"
         "变体 2（同样的选股，不加波动率目标）、SPY 买入持有、SPY + 波动率目标 15%。成本单边 10bp。",
         "- 成交假设：主口径是调仓日**收盘价**成交（预先登记）；另算一份**下一个交易日开盘价**成交。",
         "- 账本：`paper/ledger/positions.jsonl`（每个调仓日的目标持仓）和 `paper/ledger/daily.jsonl`（每日净值），"
         "都带哈希链，每条写好后立刻 git 提交。", ""]
    if not drecs:
        nxt = tradingcal.planned_rebalances(dt.date(2000, 1, 1), n=3, start=first)
        L += ["## 状态：等待首个调仓日", "",
              f"首个调仓日是 **{first}**（周{'一二三四五六日'[first.weekday()]}），当天美东 17:00 收盘数据可用后生成第一份目标持仓，"
              f"必须在 {tradingcal.deadline(first):%Y-%m-%d %H:%M} 美东开盘前写进账本才算准时。"
              f"接下来的调仓日（按节假日表推算）：{'、'.join(str(d) for d in nxt)}。", "",
              f"目前账本里有 {len(recs)} 条调仓记录、0 条日净值记录。", ""]
        L += _se_section(0.0)
        root.mkdir(parents=True, exist_ok=True)
        _write_if_changed(root / "REPORT.md", "\n".join(L) + "\n")
        return

    c, o, nc, no, late, exp = _frames(drecs)
    last = c.index.max()
    years = (len(c) - 1) / ANN
    rl = [bool(r["late"]) for r in recs]
    L += ["## 状态", "",
          f"- 最新一天：**{last.date()}**；已跟踪 {len(c) - 1} 个交易日（约 {years:.2f} 年），{len(recs)} 次调仓。",
          f"- 调仓记录：准时 {rl.count(False)} 次，补跑 {rl.count(True)} 次；日净值记录：准时 {int((~late).sum())} 天，"
          f"补跑 {int(late.sum())} 天。（准时 = 下一个交易日美东 9:30 开盘前写进账本）",
          f"- 下一个调仓日（按节假日表推算）：{', '.join(str(d) for d in tradingcal.planned_rebalances(last, 2, first))}。",
          f"- 节假日表到 {tradingcal.CAL_END} 为止" + ("，**已不到 90 天，请更新 `paper/tradingcal.py`**。"
                                                    if (tradingcal.CAL_END - last.date()).days < 90 else "。"), ""]

    # ---- 主表
    L += ["## 表现（收盘价成交，预先登记的口径）", "",
          "| | 累计收益 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | 累计超额 vs SPY |", "|---|---|---|---|---|---|---|"]
    spy_cum = stats(c["spy"])["cum"]
    for k in ("main", "v2", "spy", "spy_vt"):
        s = stats(c[k])
        L.append(f"| {NAMES[k]} | {_pct(s['cum'])} | {_pct(s['ann'])} | {_pct(s['vol'])} | {_num(s['sharpe'])} "
                 f"| {_pct(s['mdd'])} | {_pct(s['cum'] - spy_cum)} |")
    L += ["", "**次日开盘成交**（同样的决定，下一个交易日开盘价成交）：", "",
          "| | 累计收益 | 年化波动 | 夏普 | 最大回撤 | 和收盘成交的差 |", "|---|---|---|---|---|---|"]
    for k in ("main", "v2", "spy_vt"):
        s, s0 = stats(o[k]), stats(c[k])
        L.append(f"| {OPEN_NAMES[k]} | {_pct(s['cum'])} | {_pct(s['vol'])} | {_num(s['sharpe'])} | {_pct(s['mdd'])} "
                 f"| {_pct(s['cum'] - s0['cum'])} |")
    L += ["", "年化收益在跟踪不到 3 个月时不显示。夏普的无风险利率取 0（和开发期一致），"
          "开发期主策略夏普 1.00、SPY 0.83、SPY+波动率目标 0.92（`capstone/PREREGISTRATION.md` 第 7 节）。",
          f"平均仓位：主策略 {_pct(exp['main'].iloc[1:].mean(), 0) if len(exp) > 1 else '—'}，"
          f"SPY+波动率目标 {_pct(exp['spy_vt'].iloc[1:].mean(), 0) if len(exp) > 1 else '—'}。", "", "![净值](figures/nav.png)", ""]

    # ---- 准时 vs 补跑
    hp = holding_periods(recs, c)
    L += ["## 准时和补跑的记录分开看", ""]
    if len(hp):
        L += ["| 调仓记录 | 期数 | 主策略平均每期收益 | 变体 2 | SPY |", "|---|---|---|---|---|"]
        for flag, name in [(False, "准时"), (True, "补跑")]:
            g = hp[hp["late"] == flag]
            L.append(f"| {name} | {len(g)} | {_pct(g['main'].mean(), 2) if len(g) else '—'} "
                     f"| {_pct(g['v2'].mean(), 2) if len(g) else '—'} | {_pct(g['spy'].mean(), 2) if len(g) else '—'} |")
        L.append("")
    lates = [r for r in recs if r["late"]]
    if lates:
        L += ["补跑的调仓记录（按正确的调仓日、只用当天及以前的数据补算；名单的取法见 `universe.method`）：", ""]
        for r in lates:
            L.append(f"- {r['rebalance_date']}：生成于 {r['generated_at_et']}（截止 {r['deadline_et']}）；"
                     f"名单：{r['universe']['method']}")
        L.append("")
    dl = [r for r in drecs if r["late"]]
    if dl:
        L.append(f"补跑的日净值记录 {len(dl)} 天：{', '.join(r['date'] for r in dl[:30])}"
                 + (" ……" if len(dl) > 30 else ""))
        L.append("")

    # ---- 信号
    ic = rebalance_ic(recs, mkt)
    L += ["## 信号：每个调仓日的 IC", ""]
    if len(ic):
        m, sd = ic["ic"].mean(), ic["ic"].std(ddof=1)
        t = m / (sd / np.sqrt(len(ic))) if len(ic) > 1 and sd > 0 else np.nan
        L += [f"账本里的预测和之后 5 个交易日（去均值）收益的 Spearman IC：{len(ic)} 期，均值 {m:+.3f}，"
              f"t = {_num(t)}，IC > 0 占 {(ic['ic'] > 0).mean() * 100:.0f}%。开发期周度 IC 均值 {REF_IC_MEAN:.3f}"
              f"（各测试期 IC 的范围 −0.042 到 +0.046）。", ""]
    else:
        L += ["还没有调仓日满 5 个交易日。", ""]

    # ---- 最新持仓
    r = recs[-1]
    L += [f"## 最新目标持仓（{r['rebalance_date']}，{r['n_selected']} 只，每只 {r['positions'][0]['weight'] * 100:.2f}%）", "",
          ", ".join(p["ticker"] for p in r["positions"]), "",
          f"股票池 {r['universe']['n_members']} 只（{r['universe']['method']}，抓取于 {r['universe']['fetched_at']}），"
          f"有预测的 {r['n_scored']} 只；模型期 {r['model']['block_start']}，训练于 {r['model']['trained_on']}"
          f"（{r['model']['train_start']} 至 {r['model']['train_end']}，{r['model']['n_train']:,} 行）。", ""]

    # ---- 数据修订
    if nav is not None:
        common = c.index.intersection(nav.close.index)
        diff = (nav.close.reindex(common) - c.reindex(common)).abs().max().max() if len(common) else 0.0
        L += ["## 数据核对", "",
              f"用最新下载的行情重算已记录的日收益，和账本里的最大差为 {diff:.2e}"
              "（来自数据源的事后修订；报告一律用账本里当时记下的数字）。", ""]
    L += _se_section(years)
    _write_if_changed(root / "REPORT.md", "\n".join(L) + "\n")

    out = pd.concat([nc.add_prefix("nav_close_"), no.add_prefix("nav_open_"), exp.add_prefix("exposure_"),
                     late.rename("late")], axis=1)
    out.index.name = "date"
    out.to_csv(root / "nav.csv", float_format="%.8f")
    _figure(nc, no, root / "figures" / "nav.png")


def main() -> None:
    from paper import prices
    from paper.run import PAPER_DIR, ledgers
    pos, daily = ledgers(PAPER_DIR)
    recs, drecs = pos.verify(), daily.verify()
    mkt = None
    cache = prices.PriceCache(PAPER_DIR)
    if cache.path.exists() and drecs:
        mkt = prices.build_market(cache.load(), drecs[-1]["date"])
    write_report(PAPER_DIR, recs, drecs, mkt, dt.datetime.now(tradingcal.UTC), tradingcal.first_rebalance_date())
    print("已写", PAPER_DIR / "REPORT.md")


if __name__ == "__main__":
    main()
