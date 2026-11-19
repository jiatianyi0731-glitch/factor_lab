import numpy as np
import pandas as pd
import pytest

import config
from data.loader import to_panel


def make_synthetic_long(n_tickers: int = 30, n_days: int = 700, seed: int = 0) -> pd.DataFrame:
    """Random-walk OHLCV long table with a few gaps (deterministic)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    rows = []
    for j in range(n_tickers):
        r = rng.normal(0.0003, 0.02, n_days)
        adj = 50 * np.exp(np.cumsum(r))
        close = adj * 1.01
        df = pd.DataFrame({
            "date": dates, "ticker": f"T{j:02d}",
            "open": close * (1 + rng.normal(0, 0.003, n_days)),
            "high": close * 1.01, "low": close * 0.99, "close": close, "adj_close": adj,
            "volume": rng.integers(1e5, 1e6, n_days).astype(float),
        })
        if j == 1:  # late listing
            df = df.iloc[300:]
        if j == 2:  # a short gap (filled) and a long gap (not filled)
            df = df.drop(df.index[100:103]).drop(df.index[400:410])
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def synth_long():
    return make_synthetic_long()


@pytest.fixture
def synth_panel(synth_long):
    return to_panel(synth_long, benchmark="NONE")


def real_panel_or_skip():
    if not config.PRICES_PATH.exists():
        pytest.skip("price cache not downloaded (run python -m data.download)")
    from data.loader import load_panel
    return load_panel(include_holdout=True)
