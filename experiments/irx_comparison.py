"""Rate comparisons without any price loader or holdout entry point."""
import pandas as pd

import config
from capstone.rates import cash_returns, read_irx
from metrics import perf_stats


def compare(legacy, funded, rf):
    if not legacy.index.equals(funded.index):
        raise ValueError("comparison requires identical intervals")
    rows = {}
    for key in legacy:
        old = perf_stats(legacy[key], 252)
        new = perf_stats(funded[key], 252, rf)
        rows[key] = [old["ann_return"], new["ann_return"], old["sharpe"], new["sharpe"]]
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=["CAGR_zero", "CAGR_IRX", "Sharpe_zero", "Sharpe_IRX"])


def development_comparison(bundle, prediction, quotes):
    """Caller supplies a physically isolated, pre-cutoff development bundle."""
    from capstone import engine, spec
    dates = bundle.ds.panel.dates
    if bundle.is_holdout or dates.max() >= config.HOLDOUT_START:
        raise ValueError("development only")
    rf = cash_returns(dates, quotes)
    universe = bundle.universe("pit")
    strategies = [s for s in spec.STRATEGIES if s.features == "price"]

    def evaluate(rate):
        series = {s.key: engine.run_strategy(bundle, s, prediction, universe=universe,
                                              risk_free=rate).daily for s in strategies}
        index = engine.common_index(list(series.values()))
        series["SPY"] = engine.spy_daily(bundle, index)
        series["SPY_VT"] = engine.spy_vol_target(bundle, index, risk_free=rate)
        return pd.DataFrame(series).loc[index]

    return compare(evaluate(None), evaluate(rf), rf)


def saved_comparison(quotes):
    # Fully invested rows only. First interval start absent from the daily CSV.
    data = pd.read_csv(config.RESULTS_DIR / "capstone_holdout_daily_pit.csv",
                       usecols=["date", "v1_step1_weekly", "v2_no_voltarget", "SPY", "EW"],
                       index_col="date", parse_dates=True)
    rf = cash_returns(data.index, quotes)
    return compare(data.iloc[1:], data.iloc[1:], rf)


if __name__ == "__main__":
    quotes = read_irx(config.CACHE_DIR / "irx_yahoo.json")
    print(saved_comparison(quotes).to_csv())
