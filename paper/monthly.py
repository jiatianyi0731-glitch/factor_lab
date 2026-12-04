"""月度检查（只读）：漏记、准时 / 补跑、哈希链、提交时间、数据核对，配一张「策略 vs SPY」累计净值图。

    .venv/bin/python -m paper.monthly            # 上个月（已经生成过就不重写）
    .venv/bin/python -m paper.monthly 2026-11    # 指定月份；月份还没结束时只写预览到 paper/logs/，不提交

输出 ``paper/monthly/YYYY-MM.md`` 和 ``YYYY-MM.png``，只提交这两个新文件。
**不改账本、不改任何设定、不下载任何数据**（数据核对只读 ``paper/cache/`` 里已有的行情）。

定时任务（``paper.tick``）每小时会调用 :func:`auto`：每月 1 日起，上个月最后一个交易日已经记进账本，
就生成上个月的月报并弹 macOS 通知；如果到 8 日数据还没齐，也照样生成，并在月报里列出漏记的日子。
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
from paper import alert, frozen, gitops, tradingcal
from paper import report as preport
from paper.ledger import Ledger, LedgerTampered
from paper.universe import SnapshotStore

PAPER_DIR = Path(__file__).resolve().parent
NAMES = {"main": "主策略", "v2": "变体 2（不加波动率目标）", "spy": "SPY 买入持有", "spy_vt": "SPY + 波动率目标"}
FONT = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]


def month_bounds(ym: str) -> tuple[dt.date, dt.date]:
    a = dt.date.fromisoformat(ym + "-01")
    b = (pd.Timestamp(a) + pd.offsets.MonthEnd(0)).date()
    return a, b


def _pct(x, d=1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _pp(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.1f} 个百分点"


# ----------------------------------------------------------------------------
# 检查
# ----------------------------------------------------------------------------
def chain_status(root) -> dict:
    out = {}
    for name, lg in [("调仓账本 positions.jsonl", Ledger(Path(root) / "ledger" / "positions.jsonl", "rebalance_date")),
                     ("日净值账本 daily.jsonl", Ledger(Path(root) / "ledger" / "daily.jsonl", "date")),
                     ("名单抓取记录 fetch_log.jsonl", SnapshotStore(root).log)]:
        try:
            out[name] = f"完好（{len(lg.verify())} 条）"
        except LedgerTampered as e:
            out[name] = f"**校验失败**：{e}"
    return out


def first_commit_times(repo, relpath: str, key: str) -> dict[str, dt.datetime]:
    """账本里每条记录第一次出现在 git 里的提交时间（git 历史只读）。"""
    p = subprocess.run(["git", "log", "--reverse", "--format=%H %cI", "--", relpath], cwd=repo,
                       capture_output=True, text=True)
    out: dict[str, dt.datetime] = {}
    if p.returncode != 0:
        return out
    import json
    for line in p.stdout.splitlines():
        h, t = line.split(" ", 1)
        q = subprocess.run(["git", "show", f"{h}:{relpath}"], cwd=repo, capture_output=True, text=True)
        if q.returncode != 0:
            continue
        for row in q.stdout.splitlines():
            try:
                k = json.loads(row).get(key)
            except ValueError:
                continue
            if k is not None and k not in out:
                out[k] = dt.datetime.fromisoformat(t)
    return out


def expected_days(first, a, b) -> list[dt.date]:
    lo = max(first, a)
    return tradingcal.trading_days(lo, b) if lo <= b else []


def expected_rebalances(first, a, b) -> list[dt.date]:
    out = [first] if a <= first <= b else []
    out += [d for d in tradingcal.planned_rebalances(first, n=10_000, start=first) if a <= d <= b]
    return sorted(set(out))


# ----------------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------------
def figure(nav: pd.DataFrame, a: dt.date, b: dt.date, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams["font.family"] = ([f for f in FONT if f in have] or ["DejaVu Sans"])[:1]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=110)
    surface, ink, muted = "#fcfcfb", "#0b0b0b", "#52514e"
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    x0, x1 = nav.index[0], nav.index[-1]
    ax.axvspan(max(pd.Timestamp(a), x0), min(pd.Timestamp(b), x1), color="#ecebe7", lw=0, zorder=0)
    ends = []
    for k in ("main", "v2", "spy", "spy_vt"):
        ax.plot(nav.index, nav[k], color=preport.COLORS[k], lw=2, label=NAMES[k], zorder=3)
        ends.append((float(nav[k].iloc[-1]), k))
    ax.axhline(1.0, color=muted, lw=0.6, zorder=1)
    # 线尾直接标注（按位置排开，避免重叠）
    ends.sort()
    ys, gap = [], (nav.max().max() - nav.min().min() or 0.02) * 0.07
    for y, k in ends:
        y2 = max(y, ys[-1] + gap) if ys else y
        ys.append(y2)
        ax.annotate(f"{NAMES[k].split('（')[0]} {(y - 1) * 100:+.1f}%", xy=(nav.index[-1], y2), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color=ink, annotation_clip=False)
    ax.set_title(f"累计净值（收盘价成交）· 起点 {nav.index[0].date()} · 灰色 = 本月", loc="left", fontsize=10,
                 color=ink)
    ax.set_ylabel("净值（起点 = 1）", color=muted, fontsize=9)
    ax.tick_params(colors=muted, labelsize=8)
    ax.grid(axis="y", color="#e2e1dd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    import matplotlib.dates as mdates
    pad = max((x1 - x0) * 0.02, pd.Timedelta(hours=12))
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 月报
# ----------------------------------------------------------------------------
def build(ym: str, root=PAPER_DIR, now: dt.datetime | None = None, repo=config.ROOT,
          use_cache: bool = True, forward_start=None) -> tuple[str, pd.DataFrame | None]:
    """返回 (月报正文, 画图用的累计净值)。只读。"""
    root = Path(root)
    now = now or dt.datetime.now(tradingcal.UTC)
    a, b = month_bounds(ym)
    first = tradingcal.first_rebalance_date(forward_start)
    T = tradingcal.latest_completed(now)
    b_eff = min(b, T)
    complete = T >= b or tradingcal.trading_days(T + dt.timedelta(days=1), b) == []
    chains = chain_status(root)
    try:
        recs = Ledger(root / "ledger" / "positions.jsonl", "rebalance_date").verify()
        drecs = Ledger(root / "ledger" / "daily.jsonl", "date").verify()
    except LedgerTampered:
        recs, drecs = [], []
    L = [f"# 模拟盘月报 · {a.year} 年 {a.month} 月" + ("" if complete else f"（预览，截至 {b_eff}）"), "",
         f"> 生成于 {now.astimezone(tradingcal.ET):%Y-%m-%d %H:%M} 美东时间（北京时间 "
         f"{now.astimezone(dt.timezone(dt.timedelta(hours=8))):%m-%d %H:%M}）。只读账本，不改任何记录和设定。"
         "**纸面记录，不下任何真实订单。**", ""]

    # ---- 检查
    exp_d = expected_days(first, a, b_eff)
    rec_d = {r["date"] for r in drecs}
    miss_d = [d for d in exp_d if str(d) not in rec_d]
    exp_r = expected_rebalances(first, a, b_eff)
    rec_r = {r["rebalance_date"] for r in recs}
    miss_r = [d for d in exp_r if str(d) not in rec_r]
    md = [r for r in drecs if a <= dt.date.fromisoformat(r["date"]) <= b]
    mr = [r for r in recs if a <= dt.date.fromisoformat(r["rebalance_date"]) <= b]
    lt = lambda rs: (sum(not r["late"] for r in rs), sum(bool(r["late"]) for r in rs))  # noqa: E731
    ct_r = first_commit_times(repo, "paper/ledger/positions.jsonl", "rebalance_date")
    ct_d = first_commit_times(repo, "paper/ledger/daily.jsonl", "date")

    def proof(rs, key, ct):
        ok, bad, none = 0, [], []
        for r in rs:
            t = ct.get(r[key])
            if t is None:
                none.append(r[key])
            elif t <= dt.datetime.fromisoformat(r["deadline_et"]):
                ok += 1
            else:
                bad.append(r[key])
        return ok, bad, none

    pr, pdl = proof(mr, "rebalance_date", ct_r), proof(md, "date", ct_d)
    all_ok = (not miss_d and not miss_r and all(v.startswith("完好") for v in chains.values())
              and not pr[1] and not pdl[1])
    L += ["## 一句话", ""]
    if not md:
        L += [f"这个月还没有任何日净值记录（跟踪从 {first} 收盘开始）。", ""]
    L += ["## 1. 记录有没有出问题", "",
          "**结论：" + ("这个月的记录完整、准时，账本没有被改过。**" if all_ok else "有需要注意的地方，见下面。**"), "",
          "| 检查 | 结果 |", "|---|---|"]
    for k, v in chains.items():
        L.append(f"| 哈希链：{k} | {v} |")
    L.append(f"| 应记的交易日（{max(first, a) if exp_d else '—'} 至 {b_eff}） | {len(exp_d)} 天，"
             f"{'全部记了' if not miss_d else '**漏记 ' + str(len(miss_d)) + ' 天：' + ', '.join(map(str, miss_d)) + '**'} |")
    L.append(f"| 应有的调仓日 | {', '.join(map(str, exp_r)) or '本月没有'}；"
             f"{'全部记了' if not miss_r else '**漏记：' + ', '.join(map(str, miss_r)) + '**'} |")
    L.append(f"| 本月调仓记录：准时 / 补跑 | {lt(mr)[0]} / {lt(mr)[1]} |")
    L.append(f"| 本月日净值记录：准时 / 补跑 | {lt(md)[0]} / {lt(md)[1]} |")
    L.append(f"| 累计（自 {first} 起）调仓：准时 / 补跑 | {lt(recs)[0]} / {lt(recs)[1]} |")
    L.append(f"| 累计日净值：准时 / 补跑 | {lt(drecs)[0]} / {lt(drecs)[1]} |")
    L.append(f"| git 提交时间早于截止时间（本月调仓 / 日净值） | {pr[0]}/{len(mr)}，{pdl[0]}/{len(md)}"
             + (f"；**晚于截止：{', '.join(pr[1] + pdl[1])}**" if pr[1] or pdl[1] else "")
             + (f"；还没提交：{', '.join(pr[2] + pdl[2])}" if pr[2] or pdl[2] else "") + " |")
    L += ["", "「准时」= 美东收盘后、下一个交易日美东 9:30 开盘前写进账本；「补跑」= Mac 关机、睡眠或断网错过了，"
          "之后按正确的调仓日补算（只用当天及以前的数据），标 `late=true`。git 提交时间由 git 历史独立核对。", ""]

    if not md:
        return "\n".join(L + _caveat(0.0)) + "\n", None

    # ---- 表现
    idx = pd.DatetimeIndex([r["date"] for r in drecs])
    c = pd.DataFrame([r["close"]["ret"] for r in drecs], index=idx)
    o = pd.DataFrame([r["next_open"]["ret"] for r in drecs], index=idx)
    nav = pd.DataFrame([r["close"]["nav"] for r in drecs], index=idx)
    nav = nav[nav.index <= pd.Timestamp(b)]
    cm = c[(c.index >= pd.Timestamp(a)) & (c.index <= pd.Timestamp(b))]
    om = o.reindex(cm.index)
    mret = (1 + cm).prod() - 1
    oret = (1 + om).prod() - 1
    cum = nav.iloc[-1] - 1
    n_ret_m = int((cm.index > pd.Timestamp(first)).sum())
    n_ret = len(nav) - 1
    peak = nav.cummax()
    mdd = (nav / peak - 1).min()
    exp_main = pd.Series([r["exposure"]["main"] for r in md])
    L[L.index("## 一句话") + 2:L.index("## 一句话") + 2] = [
        f"本月 {n_ret_m} 个交易日：主策略 {_pct(mret['main'])}，SPY {_pct(mret['spy'])}"
        f"（主策略{'多' if mret['main'] >= mret['spy'] else '少'}赚 {abs(mret['main'] - mret['spy']) * 100:.1f} 个百分点）。"
        f"自 {first} 起累计：主策略 {_pct(cum['main'])}，SPY {_pct(cum['spy'])}。"
        f"样本只有 {n_ret} 个交易日，这些数字主要是运气，不能用来判断策略好坏（见第 4 节）。", ""]
    L += ["## 2. 本月和累计表现（收盘价成交，预先登记的口径）", "",
          "| | 本月 | 本月（次日开盘成交） | 累计 | 累计最大回撤 | 累计比 SPY |", "|---|---|---|---|---|---|"]
    for k in ("main", "v2", "spy", "spy_vt"):
        L.append(f"| {NAMES[k]} | {_pct(mret[k])} | {_pct(oret[k]) if k in oret else '同左'} | {_pct(cum[k])} "
                 f"| {_pct(mdd[k])} | {_pp(cum[k] - cum['spy']) if k != 'spy' else '—'} |")
    L += ["", f"![累计净值](./{a:%Y-%m}.png)", "",
          "大白话：",
          f"- 主策略这个月{'赚' if mret['main'] >= 0 else '亏'}了 {abs(mret['main']) * 100:.1f}%，"
          f"同期 SPY {'涨' if mret['spy'] >= 0 else '跌'}了 {abs(mret['spy']) * 100:.1f}%。",
          f"- 主策略本月平均只投了 {exp_main.mean() * 100:.0f}% 的钱在股票上（波动率目标 15%：持仓篮子越波动，仓位越低），"
          "其余是现金。所以它的涨跌幅通常比变体 2（满仓）小。",
          f"- 变体 2 是同一份选股但一直满仓：本月 {_pct(mret['v2'])}，它和 SPY 的差主要反映**选股**；"
          f"主策略和「SPY + 波动率目标」（本月 {_pct(mret['spy_vt'])}）的差，才是在同样控制风险时选股带来的差别。",
          "- 「次日开盘成交」是更现实的成交方式：两者的差就是「收盘价成交」这个假设的代价或好处，月度上有正有负是正常的。", ""]

    # ---- 调仓
    L += ["## 3. 本月调仓", ""]
    if mr:
        for r in mr:
            k = recs.index(r)
            now_set = {p["ticker"] for p in r["positions"]}
            prev = {p["ticker"] for p in recs[k - 1]["positions"]} if k > 0 else set()
            inn, out = sorted(now_set - prev), sorted(prev - now_set)
            L.append(f"- **{r['rebalance_date']}**（{'补跑' if r['late'] else '准时'}，生成于 {r['generated_at_et'][:16]} 美东）："
                     f"{r['n_selected']} 只，每只 {100 / r['n_selected']:.0f}%。"
                     + (f"新买入 {len(inn)} 只，卖出 {len(out)} 只。" if k > 0 else "第一次建仓。")
                     + f" 股票池 {r['universe']['n_members']} 只（{r['universe']['method']}）。")
        L.append("")
    else:
        L += ["本月没有调仓。", ""]

    # ---- 数据核对（只读缓存）
    mkt = None
    if use_cache:
        try:
            from paper import prices
            from paper.sim import compute_nav
            cache = prices.PriceCache(root)
            if cache.path.exists():
                mkt = prices.build_market(cache.load(), drecs[-1]["date"])
                recomputed = compute_nav(recs, mkt, drecs[-1]["date"]).close
                d = (recomputed.reindex(cm.index) - cm).abs()
                cum_led = (1 + cm).prod() - 1
                cum_new = (1 + recomputed.reindex(cm.index).fillna(0)).prod() - 1
                worst = d.max(axis=1).idxmax() if d.notna().any().any() else None
                L += ["## 数据核对", "",
                      f"用本机缓存里最新的行情重算本月的日收益，和账本里当时记下的数字相比："
                      f"单日最大差 {d.max().max() * 100:.3f} 个百分点"
                      + (f"（{worst.date()}）" if worst is not None and d.max().max() > 1e-9 else "")
                      + f"；本月累计，主策略 账本 {_pct(cum_led['main'], 2)} / 重算 {_pct(cum_new['main'], 2)}，"
                        f"变体 2 账本 {_pct(cum_led['v2'], 2)} / 重算 {_pct(cum_new['v2'], 2)}。",
                      "差别来自数据源事后修订，或者当天有几只股票临时没下载到（按规则当天按最后价格计）。"
                      "报告一律用账本里当时记下的数字，不回头改。", ""]
        except Exception as e:  # 缓存不完整不影响月报
            L += ["## 数据核对", "", f"本机行情缓存读取失败，跳过（{type(e).__name__}）。", ""]
    if mkt is not None:
        ic = preport.rebalance_ic(mr, mkt)
        if len(ic):
            L += [f"本月调仓日的 IC（预测和之后 5 个交易日收益的秩相关）：{', '.join(f'{x:+.3f}' for x in ic['ic'])}。"
                  "开发期平均只有 +0.010，单期在 ±0.2 之间跳动是正常的。", ""]
    L += _caveat(n_ret / preport.ANN)
    return "\n".join(L) + "\n", nav


def _caveat(years: float) -> list[str]:
    se = lambda y: preport.sharpe_se(0, y)  # noqa: E731
    L = ["## 4. 提醒：样本很短，只能说明没出问题，证明不了策略有效", ""]
    if years > 0:
        L.append(f"- 到目前为止只有约 {years * 12:.1f} 个月（{years:.2f} 年）的样本。这时年化夏普的标准误约 ±{se(years):.1f}，"
                 f"相对 SPY 年化超额的标准误约 ±{preport.REF_TE['spy'] / np.sqrt(years) * 100:.0f}%"
                 "：夏普算出来是 +2 还是 −2，都和「策略其实没有优势」相容。")
    y7 = 7 / 12
    L += [f"- 到 2027 年 7 月（约 7 个月、{y7:.2f} 年）时：夏普的标准误约 ±{se(y7):.1f}，相对 SPY 年化超额的标准误约 "
          f"±{preport.REF_TE['spy'] / np.sqrt(y7) * 100:.0f}%。要让一个每年 3% 的超额在统计上站得住，大约需要 "
          f"{(2 * preport.REF_TE['spy'] / 0.03) ** 2:.0f} 年（标准误表见 `paper/REPORT.md` 的「这份样本多久之后才有统计意义」）。",
          "- 所以讲这段结果时，能说的是：**策略在事先冻结、事先记录的条件下按规则运行了 N 个月，记录完整、准时、没被改过，"
          "表现和开发期没有明显矛盾**。不能说的是：策略有效、能跑赢 SPY。",
          "- 开发期参考（`capstone/PREREGISTRATION.md` 第 7 节）：主策略夏普 1.00、最大回撤 −22%；SPY 夏普 0.83；"
          "SPY + 波动率目标 0.92。只用已入指数的股票时，主策略夏普只有 0.75。", ""]
    return L


def paths(ym: str, root=PAPER_DIR) -> tuple[Path, Path]:
    d = Path(root) / "monthly"
    return d / f"{ym}.md", d / f"{ym}.png"


def write(ym: str, root=PAPER_DIR, now=None, repo=config.ROOT, commit: bool = True, notifier=None,
          use_cache: bool = True, forward_start=None) -> Path | None:
    """生成月报。月份已结束：写 paper/monthly/ 并提交（已存在就不动）；没结束：只写预览到 paper/logs/。"""
    now = now or dt.datetime.now(tradingcal.UTC)
    a, b = month_bounds(ym)
    T = tradingcal.latest_completed(now)
    done = T >= b or not tradingcal.trading_days(T + dt.timedelta(days=1), b)
    md_p, png_p = paths(ym, root)
    if not done:
        md_p, png_p = (Path(root) / "logs" / f"monthly-preview-{ym}.md", Path(root) / "logs" / f"monthly-preview-{ym}.png")
    elif md_p.exists():
        print(f"{md_p} 已存在，不重写")
        return None
    text, nav = build(ym, root, now, repo, use_cache, forward_start)
    if nav is not None:
        figure(nav, a, b, png_p)
        text = text.replace(f"./{ym}.png", f"./{png_p.name}")
    md_p.parent.mkdir(parents=True, exist_ok=True)
    md_p.write_text(text, encoding="utf-8")
    if done and commit:
        sha = gitops.commit_paths(repo, [md_p, png_p], f"模拟盘月报：{a.year} 年 {a.month} 月（只读检查，不改账本）")
        print(f"已提交 {sha[:10] if sha else '（无变化）'}")
    if done and notifier:
        notifier(f"{a.month} 月模拟盘月报已生成", f"paper/monthly/{ym}.md")
    return md_p


def previous_month(now: dt.datetime) -> str:
    d = now.astimezone(tradingcal.ET).date().replace(day=1) - dt.timedelta(days=1)
    return f"{d:%Y-%m}"


def auto(now: dt.datetime, root=PAPER_DIR, repo=config.ROOT, notifier=alert.notify, forward_start=None) -> Path | None:
    """定时任务调用：上个月的月报还没生成、而且数据齐了（或者已经到 8 日）就生成。"""
    ym = previous_month(now)
    a, b = month_bounds(ym)
    if b < tradingcal.first_rebalance_date(forward_start) or paths(ym, root)[0].exists():
        return None
    drecs = Ledger(Path(root) / "ledger" / "daily.jsonl", "date").verify()
    last_day = tradingcal.prev_trading_day(b + dt.timedelta(days=1))
    have = bool(drecs) and dt.date.fromisoformat(drecs[-1]["date"]) >= last_day
    if not have and now.astimezone(tradingcal.ET).day < 8:
        return None
    return write(ym, root, now, repo, commit=True, notifier=notifier, forward_start=forward_start)


def main(argv) -> int:
    ym = argv[0] if argv else previous_month(dt.datetime.now(tradingcal.UTC))
    p = write(ym)
    if p:
        print(f"已写 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
