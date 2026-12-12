"""收尾步骤的计算核心：开发期和保留集走**同一套**函数，只是 ``Bundle`` 不同。

    from capstone.data import load_bundle
    from capstone.engine import evaluate_period
    out = evaluate_period(load_bundle("dev"))   # dict：表格行 + 日收益序列

时间约定都沿用第 1、2 步：第 t 天收盘出预测、收盘成交；选股组合的日收益扣第 1 步的调仓成本；
波动率目标在第 t 天收盘按篮子的事前 EWMA 定仓位，赚 t+1 天的收益，剩下的钱持有现金（旧口径收益 0，可传入实际区间利率）。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json

import numpy as np
import pandas as pd

import config
from backtest import backtest_long_only, long_short_returns
from capstone import spec
from capstone.data import Bundle, qwen_events
from capstone.portfolio import DailyPortfolio, basket_ewma, daily_long_only
from metrics import cross_sectional_ic, ic_summary, perf_stats, subperiod
from models import MODELS, walk_forward_predict
from pipeline import to_wide
from vol.baselines import ewma_vol
from vol.targeting import PositionResult, vol_target_returns

ANN = 252


# ----------------------------------------------------------------------------
# 预测
# ----------------------------------------------------------------------------
def feature_matrix(bundle: Bundle, features: str) -> pd.DataFrame:
    ds = bundle.ds
    if features == "price":
        return ds.X
    if features == "price+qwen_raw":
        from text.features import sentiment_features
        S = sentiment_features(qwen_events(bundle, spec.QWEN_RAW), ds.panel.dates, ds.mask)
        return ds.X.join(S).fillna({c: 0.5 for c in S.columns})   # 和第 4 步 T6 完全相同
    raise ValueError(features)


def _cache_identity(bundle, model, features, X):
    manifest = config.DATA_DIR / "prices_manifest.csv"
    digest = hashlib.sha256()
    digest.update(repr(list(X.dtypes.items())).encode())
    digest.update(str(bundle.ds.y.dtype).encode())
    for data in (X, bundle.ds.y):
        digest.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
    folds = [[[str(d[0]), str(d[-1]), hashlib.sha256(pd.DatetimeIndex(d).asi8.tobytes()).hexdigest()]
              for d in split] for split in bundle.splits]
    return dict(period=bundle.period, model=model, features=features,
                model_params=vars(MODELS[model]()),
                manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                inputs=digest.hexdigest(), spec=spec.spec_hash(), folds=folds,
                cutoff=str(bundle.holdout_start))


def predictions(bundle: Bundle, model: str, features: str) -> pd.Series:
    """Cache only identified predictions, never reuse legacy files."""
    X = feature_matrix(bundle, features)
    dates = X.index.get_level_values("date")
    expected = X.index[dates.isin(bundle.test_dates)].sort_values()

    def validate(pred):
        if not pred.index.equals(expected) or not pred.index.is_unique:
            raise ValueError("unexpected prediction dates or tickers")
        d = pred.index.get_level_values("date")
        if bundle.is_holdout:
            assert d.min() >= bundle.holdout_start, "保留集的预测只能在保留集期间"
        elif bundle.period == "dev" and (d >= bundle.holdout_start).any():
            raise ValueError("development prediction crosses cutoff")
        return pred

    path = None
    if bundle.cache_dir is not None:
        identity = _cache_identity(bundle, model, features, X)
        encoded = json.dumps(identity, sort_keys=True).encode()
        path = bundle.cache_dir / ("capstone_v3_" + hashlib.sha256(encoded).hexdigest() + ".parquet")
        meta = path.with_suffix(".json")
        if path.exists():
            metadata = json.loads(meta.read_bytes()) if meta.exists() else {}
            if metadata.get("identity") != json.loads(encoded):
                raise ValueError("prediction cache identity mismatch")
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != metadata.get("sha256"):
                raise ValueError("prediction cache checksum mismatch")
            return validate(pd.read_parquet(BytesIO(payload))["pred"])
    pred, info = walk_forward_predict(MODELS[model], X, bundle.ds.y, bundle.splits)
    validate(pred)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = pred.to_frame("pred").to_parquet()
        metadata = {"identity": identity, "sha256": hashlib.sha256(payload).hexdigest()}
        with meta.open("x") as stream:
            json.dump(metadata, stream, sort_keys=True)
        with path.open("xb") as stream:
            stream.write(payload)
        pd.DataFrame(info).to_csv(path.with_name(path.stem + "_folds.csv"), index=False, mode="x")
    return pred


def restrict(pred: pd.Series, universe: pd.DataFrame | None) -> pd.Series:
    """只保留 ``universe`` 为 True 的 (日期, 股票)。"""
    if universe is None:
        return pred
    keep = universe.stack(future_stack=True).reindex(pred.index).fillna(False).to_numpy(bool)
    return pred[keep]


def rebal_dates(bundle: Bundle, pred: pd.Series) -> pd.DatetimeIndex:
    d = pred.index.get_level_values("date").unique()
    return bundle.ds.week_ends.intersection(d)


# ----------------------------------------------------------------------------
# 策略
# ----------------------------------------------------------------------------
@dataclass
class StrategyRun:
    strategy: spec.Strategy
    daily: pd.Series                  # 最终的日收益（扣全部成本）
    port: DailyPortfolio              # 选股组合（不缩放）
    overlay: PositionResult | None    # 波动率目标（None = 不加）

    def row(self) -> dict:
        out = {"选股周换手": self.port.avg_turnover}
        if self.overlay is not None:
            s = self.overlay.stats()
            out.update({"平均仓位": s["avg_weight"], "择时年换手": s["turnover_per_year"]})
        else:
            out.update({"平均仓位": 1.0, "择时年换手": 0.0})
        return out


def run_strategy(bundle: Bundle, strat: spec.Strategy, pred: pd.Series, cost_bps: float = spec.COST_BPS,
                 universe: pd.DataFrame | None = None, risk_free: pd.Series | None = None) -> StrategyRun:
    adj = bundle.ds.panel.adj_close
    p = restrict(pred, universe)
    rebal = rebal_dates(bundle, p)
    port = daily_long_only(to_wide(p), adj, rebal, top_frac=strat.top_frac, cost_bps=cost_bps,
                           every=strat.every, buffer_frac=strat.buffer_frac)
    # 核对：日收益复利后 = 第 1 步回测的周收益
    ref = backtest_long_only(to_wide(p), adj, rebal, top_frac=strat.top_frac, cost_bps=cost_bps,
                             every=strat.every, buffer_frac=strat.buffer_frac)
    comp = (1 + port.daily).groupby(np.searchsorted(rebal[1:], port.daily.index)).prod() - 1
    assert np.allclose(comp.to_numpy(), ref.returns.to_numpy(), atol=1e-10), "日收益和第 1 步周收益对不上"
    overlay = None
    daily = port.daily
    if strat.vol_target is not None:
        if strat.vol_forecast != "ewma":
            raise ValueError(strat.vol_forecast)
        f = basket_ewma(port.baskets, adj)
        overlay = vol_target_returns(port.daily, f, target_vol=strat.vol_target, max_weight=strat.max_weight,
                                     band=strat.band, cost_bps=cost_bps, risk_free=risk_free)
        daily = overlay.returns
    return StrategyRun(strat, daily.rename(strat.key), port, overlay)


def spy_daily(bundle: Bundle, index: pd.DatetimeIndex) -> pd.Series:
    r = bundle.ds.panel.spy["adj_close"].pct_change()
    return r.reindex(index).rename("SPY")


def spy_vol_target(bundle: Bundle, index: pd.DatetimeIndex, cost_bps: float = spec.COST_BPS,
                   risk_free: pd.Series | None = None) -> pd.Series:
    """对照：SPY 加同样的波动率目标（SPY 自己的 EWMA 预测，15%，5 个百分点不调整区间）。"""
    adj = bundle.ds.panel.spy["adj_close"]
    r = adj.pct_change()
    f = ewma_vol(adj)
    start = index[0]
    d0 = r.index[r.index.get_loc(start) - 1]   # 第一个收益日前一天收盘建仓
    res = vol_target_returns(r.loc[d0:], f.loc[d0:], target_vol=spec.BENCH_VOL_TARGET,
                             band=spec.MAIN.band, cost_bps=cost_bps, risk_free=risk_free)
    return res.returns.reindex(index).rename("SPY_VT")


def equal_weight_daily(bundle: Bundle, rebal: pd.DatetimeIndex, universe: pd.DataFrame | None) -> pd.Series:
    """等权买入整个股票池（每周调仓，不扣成本），拆成日收益。"""
    m = bundle.ds.mask if universe is None else universe
    ones = m.astype(float).where(m)
    port = daily_long_only(ones, bundle.ds.panel.adj_close, rebal, top_frac=1.0, cost_bps=0.0, every=1)
    return port.daily.rename("EW")


# ----------------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------------
def perf(r: pd.Series, spy: pd.Series, spy_vt: pd.Series | None = None) -> dict:
    s = perf_stats(r, ANN)
    b = perf_stats(spy.reindex(r.index), ANN)
    out = {"年化收益": s["ann_return"], "年化波动": s["ann_vol"], "夏普": s["sharpe"], "最大回撤": s["max_drawdown"],
           "超额(vs SPY)": s["ann_return"] - b["ann_return"]}
    if spy_vt is not None:
        out["超额(vs SPY+波动率目标)"] = s["ann_return"] - perf_stats(spy_vt.reindex(r.index), ANN)["ann_return"]
    return out


def signal_stats(bundle: Bundle, pred: pd.Series) -> tuple[dict, pd.Series]:
    """模型层面：周度 IC、多空（前 10% − 后 10%，不扣成本）夏普。"""
    rebal = rebal_dates(bundle, pred)
    ic = cross_sectional_ic(pred, bundle.ds.y, dates=rebal)
    s = ic_summary(ic)
    ls = long_short_returns(to_wide(pred), bundle.ds.panel.adj_close, rebal)
    return ({"IC 均值": s["mean"], "IC t": s["t_stat"], "IC>0 占比": s["pct_pos"], "周数": s["n"],
             "多空年化": perf_stats(ls, config.PERIODS_PER_YEAR)["ann_return"],
             "多空夏普": perf_stats(ls, config.PERIODS_PER_YEAR)["sharpe"]}, ic)


def paired_ic(ic_new: pd.Series, ic_base: pd.Series) -> dict:
    d = (ic_new - ic_base.reindex(ic_new.index)).dropna()
    return {"IC 差均值": float(d.mean()), "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), "周数": len(d)}


def common_index(series: list[pd.Series]) -> pd.DatetimeIndex:
    idx = series[0].dropna().index
    for s in series[1:]:
        idx = idx.intersection(s.dropna().index)
    return idx


# ----------------------------------------------------------------------------
# 一个时期的完整评估
# ----------------------------------------------------------------------------
def evaluate_period(bundle: Bundle, strategies=spec.STRATEGIES, universes=(None, "pit"),
                    cost_grid=spec.COST_GRID_BPS, subperiods=None, preds: dict | None = None) -> dict:
    """主策略 + 变体在一个时期上的全部结果。

    返回 dict：``signal``（各特征组的 IC / 多空）、``ic_pair``（加情绪 − 价格）、
    ``table[universe]``（各策略和基准的指标）、``costs``、``subperiods``、``daily``（日收益）。
    """
    preds = dict(preds or {})
    for s in strategies:
        key = (s.model, s.features)
        if key not in preds:
            preds[key] = predictions(bundle, s.model, s.features)
    out = {"period": bundle.period, "signal": {}, "ic_pair": {}, "table": {}, "costs": {}, "daily": {},
           "subperiods": {}, "info": {}}

    # 信号层面（每个特征组一次）
    ics = {}
    for (model, feats), p in preds.items():
        for u in universes:
            row, ic = signal_stats(bundle, restrict(p, bundle.universe(u)))
            out["signal"][f"{model}|{feats}|{u or 'full'}"] = row
            ics[(model, feats, u)] = ic
    for (model, feats) in preds:
        if feats != "price" and (model, "price", None) in ics:
            for u in universes:
                out["ic_pair"][f"{model}|{feats}|{u or 'full'}"] = paired_ic(ics[(model, feats, u)],
                                                                         ics[(model, "price", u)])

    # 策略层面
    for u in universes:
        uni = bundle.universe(u)
        runs = {s.key: run_strategy(bundle, s, preds[(s.model, s.features)], universe=uni) for s in strategies}
        idx = common_index([r.daily for r in runs.values()])
        if bundle.is_holdout:
            assert idx.min() > bundle.holdout_start
        spy = spy_daily(bundle, idx)
        spy_vt = spy_vol_target(bundle, idx)
        rebal = rebal_dates(bundle, restrict(preds[(spec.MAIN.model, spec.MAIN.features)], uni))
        ew = equal_weight_daily(bundle, rebal, uni).reindex(idx)
        rows = {}
        for s in strategies:
            r = runs[s.key]
            rows[s.label] = {**perf(r.daily.reindex(idx), spy, spy_vt), **r.row()}
        rows["SPY 买入持有"] = {**perf(spy, spy, spy_vt), "选股周换手": np.nan, "平均仓位": 1.0, "择时年换手": 0.0}
        rows["SPY + 波动率目标 15%（EWMA）"] = {**perf(spy_vt, spy, spy_vt), "选股周换手": np.nan,
                                         "平均仓位": np.nan, "择时年换手": np.nan}
        rows["等权股票池（每周调仓，不扣成本）"] = {**perf(ew, spy, spy_vt), "选股周换手": np.nan,
                                         "平均仓位": 1.0, "择时年换手": 0.0}
        tag = u or "full"
        out["table"][tag] = rows
        out["info"][tag] = {"first": str(idx.min().date()), "last": str(idx.max().date()), "n_days": len(idx),
                            "avg_stocks": float(restrict(preds[(spec.MAIN.model, spec.MAIN.features)], uni)
                                                .groupby(level="date").size().mean())}
        out["daily"][tag] = pd.DataFrame({**{s.key: runs[s.key].daily.reindex(idx) for s in strategies},
                                          "SPY": spy, "SPY_VT": spy_vt, "EW": ew})
        # 第 1 步口径（周收益、52 期年化）的核对行：不加波动率目标的策略
        out["info"][tag]["weekly_check"] = {}
        for s in strategies:
            if s.vol_target is None:
                wk = runs[s.key].port.weekly
                ps = perf_stats(wk, config.PERIODS_PER_YEAR)
                out["info"][tag]["weekly_check"][s.key] = {
                    "年化收益": ps["ann_return"], "夏普": ps["sharpe"], "周换手": runs[s.key].port.avg_turnover}
        if subperiods and u is None:
            for name, a, b in subperiods:
                sub = {}
                for col, lab in [(s.key, s.label) for s in strategies] + [("SPY", "SPY 买入持有"),
                                                                           ("SPY_VT", "SPY + 波动率目标 15%（EWMA）")]:
                    r = subperiod(out["daily"][tag][col], a, b)
                    sub[lab] = perf(r, spy, spy_vt)
                out["subperiods"][name] = sub

    # 成本敏感性（完整股票池）
    if cost_grid:
        for c in cost_grid:
            runs = {s.key: run_strategy(bundle, s, preds[(s.model, s.features)], cost_bps=c) for s in strategies}
            idx = common_index([r.daily for r in runs.values()])
            spy = spy_daily(bundle, idx)
            spy_vt = spy_vol_target(bundle, idx, cost_bps=c)
            out["costs"][f"{c:g}bp"] = {s.label: {k: v for k, v in perf(runs[s.key].daily.reindex(idx), spy, spy_vt)
                                                  .items() if k in ("夏普", "超额(vs SPY)", "超额(vs SPY+波动率目标)")}
                                        for s in strategies}
    return out
