"""模拟盘的日常运行（定时任务调用的就是它）。没有任何可调参数。

    .venv/bin/python -m paper.run

每次运行：

1. 核对设定哈希（不等于 ``fda75f5b063dfddd`` 就拒绝）、校验两本账的哈希链（断了就拒绝）；
2. 算出最近一个已收盘（美东 17:00 以后）的交易日 T；T 已经记过了就直接退出（所以一天跑多少次都一样）；
3. 生成代码必须已经提交（记录里写的提交号才对得上）；
4. 抓当前的标普 500 名单（存快照），下载行情到 ``paper/cache/``；
5. 按正确的调仓日补齐所有还没记录的调仓：只用调仓日及以前的数据生成目标持仓，写进
   ``paper/ledger/positions.jsonl``，**马上** git 提交；超过下一个交易日开盘才生成的标 ``late=true``；
6. 补齐所有还没记录的交易日净值（``paper/ledger/daily.jsonl``），更新 ``paper/REPORT.md`` 和图，git 提交。

只记录，不下任何真实订单，不连接任何券商账户或交易接口。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

import config
from paper import frozen, gitops, prices, tradingcal
from paper import report as preport
from paper.ledger import Ledger, LedgerTampered
from paper.model import LGBMBackend, ModelStore, block_start, score_asof, select_top
from paper.sim import compute_nav
from paper.universe import SnapshotStore, fetch_wikipedia

PAPER_DIR = Path(__file__).resolve().parent
log = logging.getLogger("paper")


class DirtyCode(RuntimeError):
    """生成持仓用到的代码有未提交的改动。"""


def _utcnow() -> dt.datetime:
    return dt.datetime.now(tradingcal.UTC)


@dataclass
class Context:
    """一次运行的环境。正式运行全部用默认值；测试换成合成数据、假时钟、临时目录。"""

    root: Path = PAPER_DIR
    repo: Path = config.ROOT
    now: Callable[[], dt.datetime] = _utcnow
    fetch_prices: Callable = prices.yf_fetch
    fetch_universe: Callable = fetch_wikipedia
    backend: object = field(default_factory=LGBMBackend)
    git: bool = True
    forward_start: dt.date = frozen.FORWARD_START   # 只有 paper.rehearse（演练，不写正式账本）会改


def ledgers(root) -> tuple[Ledger, Ledger]:
    root = Path(root)
    return (Ledger(root / "ledger" / "positions.jsonl", key="rebalance_date"),
            Ledger(root / "ledger" / "daily.jsonl", key="date"))


@contextmanager
def _lock(root):
    p = Path(root) / ".run.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _iso(t: dt.datetime) -> str:
    return t.astimezone(tradingcal.UTC).isoformat(timespec="seconds")


def _iso_et(t: dt.datetime) -> str:
    return t.astimezone(tradingcal.ET).isoformat(timespec="seconds")


def _commit(ctx: Context, paths, msg: str):
    if not ctx.git:
        return None
    sha = gitops.commit_paths(ctx.repo, paths, msg, log=log.info)
    if sha:
        log.info("已提交 %s：%s", sha[:10], msg)
    return sha


def run(ctx: Context | None = None) -> dict:
    ctx = ctx or Context()
    spec_hash = frozen.check_spec()
    root = Path(ctx.root)
    with _lock(root) as ok:
        if not ok:
            log.info("另一个模拟盘进程正在运行，这次跳过")
            return {"status": "busy"}
        return _run_locked(ctx, root, spec_hash)


def _run_locked(ctx: Context, root: Path, spec_hash: str) -> dict:
    pos, daily = ledgers(root)
    recs, drecs = pos.verify(), daily.verify()       # 链断了会抛 LedgerTampered
    snaps = SnapshotStore(root)
    snaps.entries()
    now = ctx.now()
    T = tradingcal.latest_completed(now)
    first = tradingcal.first_rebalance_date(ctx.forward_start)
    report_paths = [root / "REPORT.md", root / "nav.csv", root / "figures" / "nav.png"]

    if T < first:
        preport.write_report(root, recs, drecs, None, now, first)
        _commit(ctx, report_paths, f"模拟盘：等待首个调仓日 {first}")
        log.info("等待首个调仓日 %s（最近一个已收盘的交易日是 %s）", first, T)
        return {"status": "waiting", "first_rebalance": str(first), "latest_completed": str(T)}
    if drecs and drecs[-1]["date"] == str(T):
        log.info("%s 已经记录过，无事可做", T)
        return {"status": "up_to_date", "latest_completed": str(T)}

    # ---- 代码必须已经提交
    if ctx.git:
        dirty = gitops.dirty_code(ctx.repo)
        if dirty:
            raise DirtyCode(f"这些代码文件有未提交的改动，拒绝生成记录：{dirty}")
        commit = gitops.head(ctx.repo)
    else:
        commit = "no-git"

    # ---- 成分股名单
    try:
        ent = snaps.record(ctx.fetch_universe(), ctx.now())
        log.info("成分股快照：%s 只（%s）", ent["n"], ent["file"])
    except Exception as e:  # 网络问题：用已有的快照，记录里会写明
        log.warning("抓取维基百科成分股失败：%s", e)
        if not snaps.entries():
            raise

    # ---- 行情
    done_r = {r["rebalance_date"] for r in recs}
    planned = [d for d in _planned(first, T) if str(d) not in done_r]
    held = sorted({p["ticker"] for r in recs for p in r["positions"]})
    latest = snaps.load(snaps.entries()[-1])["ticker"].tolist()
    cache = prices.PriceCache(root)

    lo = min([pd.Timestamp(d) for d in planned] + [pd.Timestamp(T)])
    start = pd.Timestamp(lo.year - frozen.PRICE_HISTORY_YEARS, 1, 1)

    def download(tick):
        long, info = cache.update(sorted(tick), start, T, ctx.fetch_prices)
        log.info("行情：请求 %s 只，下载到 %s 只；没下载到 %s 只（其中 %s 只沿用缓存）%s", info["requested"],
                 info["downloaded"], len(info["missing"]), len(info["kept_from_cache"]),
                 f"；{len(info['truncated'])} 只只返回了一小段历史，沿用缓存：{info['truncated'][:10]}"
                 if info.get("truncated") else "")
        return long, info

    def wanted(full: bool) -> set:
        return set(held) | {config.BENCHMARK} | (set(latest) if full else set())

    full = bool(planned)
    long, info = download(wanted(full))
    mkt = prices.build_market(long, T)
    if pd.Timestamp(T) not in mkt.dates:
        log.warning("行情里还没有 %s 的数据，稍后再试", T)
        return {"status": "data_not_ready", "latest_completed": str(T)}
    rdates = [d.date() for d in tradingcal.rebalance_dates(mkt.dates, T, first)]
    pending = [d for d in rdates if str(d) not in done_r]
    if pending and not full:   # 节假日表和数据不一致时，补下载整个股票池
        full = True
        long, info = download(wanted(True))
        mkt = prices.build_market(long, T)

    # ---- 行情不完整：上一个交易日还有数据、今天却没下载到的股票，多半是数据源临时出错，不是退市
    since = pd.Timestamp(drecs[-1]["date"]) if drecs else mkt.dates[-2]
    check = {p["ticker"] for p in recs[-1]["positions"]} if recs else set()
    if full:
        check |= set(latest)

    def suspects(lg) -> list[str]:
        last = lg.groupby("ticker")["date"].max()
        return sorted(t for t in check if t in last.index and since <= last[t] < pd.Timestamp(T))

    sus = suspects(long)
    retry = sorted(set(sus) | (set(info["missing"]) - set(long["ticker"])) | set(info.get("truncated", [])))
    if retry:
        log.warning("%s 只股票没有 %s 的数据，单独重试一次：%s", len(retry), T, retry[:20])
        try:
            long, _ = download(set(retry))
            mkt = prices.build_market(long, T)
        except prices.PriceFetchError as e:   # 重试的这几只一只都没下载到：照旧用已有数据
            log.warning("单独重试没有下载到任何数据：%s", e)
        sus = suspects(long)
    if sus:
        if ctx.now() < tradingcal.deadline(T) - dt.timedelta(minutes=30):
            log.warning("这些股票上一个交易日还有数据、%s 却没有，先不记录，下一个小时再试：%s", T, sus)
            return {"status": "data_incomplete", "latest_completed": str(T), "missing": sus}
        log.warning("离截止时间不到 30 分钟，这些股票按最后可得价格结算（视同停牌/退市）：%s", sus)

    # ---- 调仓
    store = ModelStore(root, ctx.backend, ctx.forward_start)
    new_rebals = []
    for d in pending:
        rec = make_rebalance(ctx, store, snaps, mkt, d, spec_hash, commit)
        pos.append(rec)
        new_rebals.append(rec)
        tag = "补跑" if rec["late"] else "准时"
        log.info("调仓 %s：%s 只，%s（生成于 %s，截止 %s）", d, rec["n_selected"], tag,
                 rec["generated_at_et"], rec["deadline_et"])
        block = block_start(d, ctx.forward_start)
        _commit(ctx, [pos.path, snaps.dir, *store.files(block)],
                f"模拟盘：{d} 调仓目标持仓（{tag}，{rec['n_selected']} 只）\n\n"
                f"设定哈希 {spec_hash}，数据截止 {rec['data_cutoff']}，生成于 {rec['generated_at_et']}，"
                f"截止 {rec['deadline_et']}。只记录，不下单。")

    # ---- 每日净值
    recs = pos.verify()
    new_days = []
    if recs:
        nav = compute_nav(recs, mkt, T)
        done_d = {r["date"] for r in drecs}
        last = drecs[-1] if drecs else None
        for t in nav.close.index:
            ds = str(t.date())
            if ds in done_d:
                continue
            rec = make_daily(ctx, nav, t, last, T, spec_hash, commit)
            daily.append(rec)
            last = daily.verify()[-1]
            new_days.append(ds)
        drecs = daily.verify()
        preport.write_report(root, recs, drecs, mkt, ctx.now(), first, nav=nav)
        n_late = sum(1 for r in drecs if r["date"] in new_days and r["late"])
        if new_days:
            _commit(ctx, [daily.path, snaps.dir, *report_paths],
                    f"模拟盘：{new_days[-1]} 日净值（新增 {len(new_days)} 天，其中补跑 {n_late} 天）")
    return {"status": "ok", "latest_completed": str(T), "new_rebalances": [r["rebalance_date"] for r in new_rebals],
            "new_days": new_days}


def _planned(first, T) -> list[dt.date]:
    """按节假日表，[first, T] 之间的调仓日（只用来决定要不要下载整个股票池）。"""
    out = [first] if first <= T else []
    out += [d for d in tradingcal.planned_rebalances(first, n=10_000, start=first) if d <= T]
    return out


def make_rebalance(ctx: Context, store: ModelStore, snaps: SnapshotStore, mkt, d, spec_hash, commit) -> dict:
    """调仓日 d 的目标持仓记录（只用 d 及以前的价格、d 当时的成分股）。"""
    members, umeta = snaps.members_asof(d)
    panel = mkt.asof(d)
    scores, mmeta = score_asof(store, panel, members, d)
    sel = select_top(scores, d)
    w = 1.0 / len(sel)
    gen = ctx.now()
    dl = tradingcal.deadline(d)
    nxt = tradingcal.next_trading_day(d)
    return {
        "type": "rebalance",
        "rebalance_date": str(d),
        "data_cutoff": str(panel.dates.max().date()),
        "generated_at": _iso(gen), "generated_at_et": _iso_et(gen), "deadline_et": _iso_et(dl),
        "late": gen > dl,
        "spec_hash": spec_hash, "protocol_hash": frozen.PROTOCOL_HASH, "code_commit": commit,
        "strategies": [frozen.MAIN.key, frozen.V2.key],
        "universe": umeta,
        "model": {k: v for k, v in mmeta.items() if k != "trained_now"} | {"trained_in_this_run": mmeta["trained_now"]},
        "n_scored": int(len(scores)), "n_selected": len(sel),
        "positions": [{"ticker": t, "weight": w} for t in sel],
        "scores": {k: float(v) for k, v in scores.items()},
        "fills": {"close": f"{d} 收盘价（预先登记）", "next_open": f"{nxt} 开盘价（补充）"},
        "note": "纸面记录，只记录不下单",
    }


def make_daily(ctx: Context, nav, t, last: dict | None, T, spec_hash, commit) -> dict:
    gen = ctx.now()
    dl = tradingcal.deadline(t)

    def chain(block: str, rets: dict) -> dict:
        prev = last[block]["nav"] if last else {k: 1.0 for k in rets}
        return {k: prev.get(k, 1.0) * (1.0 + float(v)) for k, v in rets.items()}

    rc = {k: float(v) for k, v in nav.close.loc[t].items()}
    ro = {k: float(v) for k, v in nav.next_open.loc[t].items()}
    return {
        "type": "daily", "date": str(t.date()), "data_cutoff": str(T),
        "generated_at": _iso(gen), "generated_at_et": _iso_et(gen), "deadline_et": _iso_et(dl), "late": gen > dl,
        "spec_hash": spec_hash, "protocol_hash": frozen.PROTOCOL_HASH, "code_commit": commit,
        "close": {"ret": rc, "nav": chain("close", rc)},
        "next_open": {"ret": ro, "nav": chain("next_open", ro)},
        "exposure": {k: float(v) for k, v in nav.exposure.loc[t].items()},
        "next_target": {k: float(v) for k, v in nav.next_target.loc[t].items()},
        "forecast": {k: float(v) for k, v in nav.forecast.loc[t].items()},
        "holding": nav.holding.loc[t],
    }


def setup_logging(root=PAPER_DIR) -> None:
    d = Path(root) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    if not log.handlers:
        fh = logging.FileHandler(d / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)


def main(argv=None) -> int:
    if argv:
        print("paper.run 没有任何参数（策略冻结在 capstone/spec.py）。查看状态用 python -m paper.status")
        return 2
    setup_logging()
    try:
        out = run()
        log.info("结果：%s", out)
        return 0
    except (frozen.SpecHashMismatch, LedgerTampered, DirtyCode) as e:
        log.error("拒绝运行：%s", e)
        return 2
    except Exception:
        log.exception("运行出错（下一次定时运行会自动重试）")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
