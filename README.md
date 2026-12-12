# factor_lab: weekly S&P 500 stock selection, tested to the point of breaking

**What.** I built a walk-forward backtest for weekly S&P 500 stock selection and used it in five steps: price factors with LightGBM, volatility forecasting and vol targeting, HMM regimes, LLM sentiment on 75,855 8-K filings, and a 10-K text network. I then combined only the parts that passed a pre-written inclusion rule into one strategy and ran the frozen final specification once, the second look at Nov 2024 – Nov 2026.
**Main result.** With the current constituent list and an entry-date filter, there is no evidence that the strategy beats SPY. On the holdout it returned 6.4%/yr vs SPY 14.3% (Sharpe 0.49 vs 0.87), and no variant survives a multiple-testing adjustment. The one result that held up is risk prediction: an ML-corrected HAR volatility forecast beats plain HAR on the holdout by 16.7% in log-MSE (DM t = 4.0).
**Why the result can be trusted.** Each model was trained on a rolling 5-year window and tested on the next 6 months, giving 28 out-of-sample test periods with a 5-day gap between training and test. Automated tests overwrite all data after day t and check that every feature computed on day t stays the same. Each result is compared with placebos: random signals, shuffled labels, shuffled scores and time-shifted positions. The S7 result was known when the final specification was designed. The recorded spec hash predates the second look in local Git history. A later next-open check used the same period a third time. Significance is adjusted for the number of configurations tried across the whole project (DSR, Holm/BH, Hansen SPA).

The full write-up (in Chinese) is in [REPORT.md](REPORT.md). Each step has its own README: [step 1](README.zh-CN.md), [step 2](vol/README.md), [step 3](regime/README.md), [step 4](text/README.md) and [step 5](text/README_network.md). Every number below comes from `REPORT.md` or `experiments/results/`.

## Setup

- **Universe**: the 503 S&P 500 constituents as of 2026-11-18, with daily data from yfinance starting in 2005. Each week the model ranks the stocks and the strategy buys the top 10% equal-weighted, long only, at 10 bp per side.
- **Development period**: 28 walk-forward test periods, 2011-01 to 2024-10. Each one trains on 5 years, tests on 6 months, and keeps a 5-day gap between the two.
- **Holdout**: 2024-11-01 onward. The dedicated capstone holdout entry point requires unlocking. Generic loaders can read the mixed cache.

## Results of the five steps (development period, out-of-sample)

| Step | What was tested | Result | Verdict |
|---|---|---|---|
| 1. Price factors | 8 price features (momentum, short-term reversal, volatility, volume, distance to 52-week high) → LightGBM, ridge, single factor | Weekly rank IC 0.010 (t = 1.60). Top-minus-bottom-decile Sharpe 0.49. Placebos ≈ 0 | Weak. Not significant even before adjusting for multiple tests (one-sided p = 0.055) |
| 2. Volatility | Forecast 5-day realized vol (HAR, EWMA, LightGBM, HAR + LightGBM residual), then scale positions to a vol target | HAR + LGBM residual beats HAR by +18.4% log-MSE (DM t 7.1) and +15.9% QLIKE. Vol targeting cuts the stock portfolio's max drawdown from −55% to about −20/−23% at similar Sharpe. The placebo (time-shifted forecast) does not | **Works.** It controls risk; it does not add return |
| 3. HMM regimes | 2/3-state Gaussian HMM with a hand-written forward filter (hmmlearn's `predict` uses smoothing, which leaks future data), go to cash in the high-vol state | Main spec Sharpe 0.67, best specs 0.83–0.87, vs plain vol targeting 0.92 and SPY 0.83 | Worse than the simpler method |
| 4. 8-K sentiment | FinBERT and Qwen2.5-7B (constrained, logprob-scored) on 75,855 filings, with anonymized and original texts | On earnings releases, Qwen's top-minus-bottom quintile day-0 reaction is +2.00% (t 9.3). The tradable CAR[1,5] is −0.12%. Adding sentiment to the LightGBM model raises its long-short Sharpe from 0.49 to 0.58, but a placebo also reaches 0.56. Weekly IC difference t = 0.55 | The LLM understands the text, but prices adjust on the announcement day |
| 5. 10-K text network | bge-small embeddings of Item 1 (business description), top-10 peers per firm per year, peer-return lead-lag | 24% of peers share the firm's GICS sub-industry, vs 1.2% at random. The raw peer-gap IC of 0.017 (t 4.4) is matched by *random* peers and comes from the firm's own short-term reversal. Increment over GICS peers: ΔIC 0.000 (t 0.14) | No information beyond what GICS sectors already provide |

## Development rerun through 2024-10-31

With cash interest held at zero, the revised missing-quote rule reproduced all 14 archived capstone rows within 1e−10 for CAGR, volatility, Sharpe and maximum drawdown. Across [eight baskets](experiments/results/dev_nav_check.csv) and 721 weekly intervals each, the largest difference between compounded daily and direct weekly returns was 1.78e−15. Synthetic gaps still matter because a missing end quote used to erase earlier gains or losses.

The [capstone rerun](experiments/results/dev_irx_comparison.csv) spans 28 folds. Predictions start on 2011-01-03, with 3,475 daily returns from 2011-01-11 through 2024-10-31 after inception. Each pair compares zero cash interest and zero risk-free rate with observed ^IRX cash accrual and daily excess Sharpe. The spread is CAGR minus SPY CAGR in percentage points. Entry dates restrict purchases only. Survivorship bias remains.

|Universe|Portfolio|CAGR old → new|Sharpe old → new|Spread vs SPY old → new|
|---|---|---:|---:|---:|
|Full|Main|14.26% → 14.64%|0.998 → 0.934|+0.71 → +1.10|
|Full|Weekly|19.51% → 19.51%|0.794 → 0.747|+5.96 → +5.96|
|Full|Biweekly unscaled|22.40% → 22.40%|0.890 → 0.843|+8.85 → +8.85|
|Full|Main + Qwen|13.18% → 13.57%|0.931 → 0.867|-0.37 → +0.02|
|Full|SPY|13.55% → 13.55%|0.831 → 0.757|+0.00 → +0.00|
|Full|SPY vol target|11.21% → 11.35%|0.916 → 0.825|-2.34 → -2.20|
|Full|Equal weight|17.76% → 17.76%|0.996 → 0.926|+4.21 → +4.21|
|Entry filter|Main|10.08% → 10.33%|0.747 → 0.675|-3.47 → -3.22|
|Entry filter|Weekly|11.18% → 11.18%|0.539 → 0.490|-2.37 → -2.37|
|Entry filter|Biweekly unscaled|15.92% → 15.92%|0.701 → 0.653|+2.37 → +2.37|
|Entry filter|Main + Qwen|9.44% → 9.72%|0.707 → 0.637|-4.11 → -3.83|
|Entry filter|SPY|13.55% → 13.55%|0.831 → 0.757|+0.00 → +0.00|
|Entry filter|SPY vol target|11.21% → 11.35%|0.916 → 0.825|-2.34 → -2.20|
|Entry filter|Equal weight|15.26% → 15.26%|0.889 → 0.818|+1.71 → +1.71|

Interest lifts the entry-filtered main strategy’s CAGR, which remains below SPY. Subtracting the risk-free return lowers Sharpe. In the [S6 weekly comparison](experiments/results/dev_weekly_comparison.csv), fully invested CAGR is unchanged. Compounding daily bill returns weekly and annualizing at 52 weeks gives full-universe weekly Sharpe for momentum, ridge, LightGBM, SPY and equal weight of 1.006 → 0.948, 0.639 → 0.595, 0.787 → 0.741, 0.865 → 0.787, 1.009 → 0.938, respectively. Long-short spreads remain signal diagnostics.

## Holdout (2024-11-05 to 2026-11-18, 511 trading days, second look)

Pre-registered main strategy: step-1 LightGBM, top decile equal-weight, rebalanced every 2 weeks, with a 15% vol target (EWMA of the held basket), 10 bp per side. Spec hash `fda75f5b063dfddd` ([PREREGISTRATION.md](capstone/PREREGISTRATION.md)).

**Current constituent list + entry-date filter.** A stock can only be bought after the date it joined the index.

| Strategy | Dev Sharpe (zero rate) | Dev excess vs SPY (zero rate) | **Holdout CAGR** | **Holdout Sharpe** | **Holdout max DD** | **Holdout excess vs SPY** |
|---|---|---|---|---|---|---|
| Main strategy | 0.75 | −3.5% | **6.4%** | **0.49** | **−12.6%** | **−7.9%** |
| Variant 2 (same picks, no vol target) | 0.70 | +2.4% | 20.5% | 0.77 | −22.5% | +6.3% |
| Main + Qwen sentiment | 0.71 | −4.1% | 5.8% | 0.44 | −13.4% | −8.5% |
| SPY buy-and-hold | 0.83 | — | 14.3% | 0.87 | −18.8% | — |
| SPY + same vol target | 0.92 | −2.3% | 9.6% | 0.76 | −15.3% | −4.6% |

**Headline holdout numbers retain zero cash interest.** Saved returns lack daily positions and trades. Positive rates generally lift idle cash returns, but drift, bands and trading costs preclude an exact reconstruction from average exposure. The excess Sharpe can fall.

For the fully invested rows below only, use the 510 common intervals between 511 saved dates (first start absent). The first return is excluded in both columns. [Yahoo ^IRX Close](https://finance.yahoo.com/quote/%5EIRX/history/) is an annual discount percentage. Use the last observed close strictly before the interval starts. With d=quote/100, [bill price per dollar](https://treasurydirect.gov/marketable-securities/understanding-pricing/) P=1−91d/360 assumes a 91-day tenor. Earn P^(−calendar days/91)−1 over weekends and holidays too. No synthetic rates. Risky weights drift against interest-bearing cash. Annual Sharpe uses √252 times mean daily excess divided by its sample SD.
| | CAGR (0) | CAGR (^IRX) | Sharpe (0) | Sharpe (^IRX) |
|---|---|---|---|---|
| V1 | 16.53% | 16.53% | 0.650 | 0.519 |
| V2 | 19.57% | 19.57% | 0.741 | 0.608 |
| SPY | 13.64% | 13.64% | 0.841 | 0.603 |
| EW | 12.48% | 12.48% | 0.854 | 0.587 |

**The same strategies on the naive universe (today's constituents, survivorship-biased):**

| Strategy | Holdout Sharpe | Holdout excess vs SPY |
|---|---|---|
| Main strategy | 1.10 | +2.8% |
| Variant 2 | 1.19 | **+26.0%** |

Most of the gap between +26.0% and +6.3% comes from 40 stocks that joined the index during the holdout, such as APP, HOOD, COIN, RDDT and VRT. They joined because they had risen, and the naive universe holds them from the start. Excluding them for the whole period gives a middle figure of +15.3%.

Other holdout checks:
- **Signal stability.** The holdout IC is 0.029 (0.025 with entry-date filter). This is inside the development range of −0.042 to +0.046. There is no sign of overfitting, but also no proof that the edge exists.
- **LLM look-ahead.** All 4,328 holdout earnings releases are dated after Qwen2.5's training cutoff. Day-0 Q5−Q1 is +2.01% on raw text and +1.99% on anonymized text. Raw minus anonymized is −0.31% (t −1.0). The model did not do better on raw text, so there is no sign it recognised the companies. The tradable window stays at about 0: CAR[1,5] = −0.16%.
- **Volatility forecast.** HAR + LGBM residual vs HAR: +16.7% log-MSE (DM t 4.0), +14.7% QLIKE (t 2.4). This is the only edge that held up on the holdout.
- **Vol targeting cost return.** It halved drawdown, but after the April 2025 crash the volatility forecast spiked and exposure was cut sharply just before the V-shaped rebound (average exposure over the holdout was 60%). From May to August 2025 the main strategy made +9.9% while SPY made +16.7%.

## Survivorship bias and multiple testing, stated plainly

**Survivorship bias.** The universe is today's constituent list, which causes two separate errors:
1. **Future joiners are present before they joined.** Only purchases are filtered. Cross-sectional ranks, demeaned labels and training still include future members.
2. **Firms that were delisted, acquired or went bankrupt are missing entirely.** This cannot be fixed with yfinance. It needs CRSP or a similar database. Current membership may overstate historical returns. The sign and size require historical membership and delisting returns.

**Multiple testing.** Across the project I counted 37 meaningfully distinct candidate configurations (lenient count) and 143 configurations whose returns I looked at (conservative count).

| Test | Result |
|---|---|
| Core signal IC (t = 1.60, one-sided p = 0.055), adjusted | Bonferroni and Holm p = 1.0; Benjamini–Hochberg q = 0.14–0.56 |
| Deflated Sharpe Ratio, variant 2 vs SPY (entry-date filter), information ratio 0.28 | 0.85 unadjusted → **0.004–0.13** at N = 37–143 (significance threshold 0.95) |
| Hansen SPA: does any tested strategy beat SPY? (entry-date filter) | p = 0.36 over 99 configurations; p = 0.31 over the 4 pre-registered strategies. Cannot reject "none beats SPY" |
| Same SPA test on the survivorship-biased universe | p = 0.02. This rejection is mostly an artifact of the bias |

**Execution check.** I moved trades from the signal-day close to the next day's open. Results stayed the same or got slightly better: main strategy holdout Sharpe 0.49 → 0.52. The stock selection's excess return comes entirely from overnight returns spread over the whole holding period; the stocks do worse than average during the trading day. The first night after the signal adds nothing, so waiting one day to trade costs nothing.

**How often the holdout was used.** I disclose it fully:
1. 2026-11-18, S7 (`2b231e6`) evaluated its own model.
2. 2026-11-20, final specification once, second look. Local commits (UTC−6) record the spec at 18:35:56 (`914b088`), phase A at 18:43:19 (`61ced3c`) and results at 18:46:27 (`ddec3a7`).
3. 2026-11-21, next-open robustness check (`ca48278`).

The S7 outcome was known before final design. About eleven minutes separate the spec and results commits. History was rewritten for email and data removal ([map](COMMIT_MAP.md)). Local timestamps cannot independently prove execution order or exclude selection bias.

## What I'd do differently

1. **Use a point-in-time universe with delisted firms from day one.** I built five steps on today's constituent list and filtered purchases afterwards. CRSP through WRDS should be the starting point, not the last item on the list.
2. **Keep a trial log from the first experiment.** I counted the trials after the fact, from READMEs and result files, which is why I can only give a range (N = 37–143). Logging every configuration as it is run makes the deflated Sharpe exact. Pre-registering each step, not only the final one, would have kept the count small.
3. **Lock the holdout until the very end.** Step 1 opened it to check its own model, so the final run was the second look. Each intermediate step should have been judged on the development period only.
4. **Run a power calculation before building.** With weekly IC ≈ 0.01 and IC volatility ≈ 0.17, a two-year holdout cannot confirm the signal: reaching t = 2 at biweekly rebalancing would take about 1,100 periods, roughly 43 years. Knowing this up front would have pointed me to problems with more statistical power, such as risk prediction, a broader or less efficient universe, or event windows I can actually trade.
5. **Make realistic execution the default.** Trading at the next open and modeling spread and impact costs should be the baseline, with close-to-close as the sensitivity check. I had it the other way round.
6. **Test the LLM where it actually adds information.** The model reads earnings releases well, but the market prices them by the close. The trading window that might be usable is between an after-hours release and the next open, which needs intraday data. Anonymizing executive names, not only company names, would also make the look-ahead check stricter.

## Forward test (paper trading)

Since the holdout has been used, the only clean out-of-sample evidence left is the future. [`paper/`](paper/README.md) runs the frozen strategy forward:

- **Start.** The first rebalance was on **2026-11-27**, at that day's close, recorded on time with 50 names. No return before that date counts.
- **Frozen spec.** The capstone spec hash `fda75f5b063dfddd` plus a forward-rules hash `5335d4bef67dd453` are checked on every run, and the job refuses to run if either changes.
- **Four tracked lines.** Main strategy, variant 2, SPY, and SPY with the same vol target. Each is computed with close execution, the pre-registered default, and next-open execution.
- **Universe.** The S&P 500 membership as it stands on each date. A forward test has no survivorship bias by construction.
- **Ledgers.** `paper/ledger/positions.jsonl` holds target holdings and `daily.jsonl` holds daily NAV. Both are append-only and **hash-chained**: each entry stores the SHA-256 of the previous one. Each entry is committed to git as soon as it is written. Holdings must be in the ledger before the next market open to count as on time; runs that catch up after a missed day are flagged `late`.
- **Schedule.** A user-level launchd job checks every hour and does whatever is due.
- **What to expect.** After one year the standard error of the Sharpe ratio is about ±1.0, and of excess vs SPY about ±11%. The forward test can detect a strategy that breaks; it cannot prove an edge. Results are reported in [`paper/REPORT.md`](paper/REPORT.md).

## Development-only verification

Use the project Python 3.11 environment. This check uses synthetic inputs and a temporary cache.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -o addopts='' -p no:cacheprovider -q tests/test_audit.py
```

For the full isolated replay, use the development scripts in the local FIX_REPORT.md appendix with the verified `data/cache/dev/` snapshot and a new output directory. Skip the one-time export. The snapshot is local. Stop if it is missing.

## Historical full-data workflow

**Do not run this block for development-only checks.** Full pytest includes real-data fixtures. The default `experiments.run_all` includes S7 holdout evaluation and `--fresh` deletes predictions. Neither `--no-holdout` nor `capstone.dev_run --price-only` prevents the generic loader from opening mixed files.

No third-party data is committed. Only download scripts are included, and each source is pinned where possible.

```bash
bash tools/setup_env.sh                                  # Python 3.11 venv via uv (on macOS also patches LightGBM's libomp path)
.venv/bin/python -m data.download                        # S&P 500 list at a fixed Wikipedia revision + yfinance daily bars + ^VIX (~1 min)
.venv/bin/python -m data.manifest                        # compare your download with the one this project used
.venv/bin/python -m pytest                               # full suite (tests that need the 8-K data are skipped)
.venv/bin/python -m experiments.run_all --fresh          # step 1: IC, backtests, placebos, robustness (~4 min)
.venv/bin/python -m capstone.dev_run --price-only        # final strategy, development period (~1 min)
# capstone.run_holdout refuses to run: the holdout result is already committed and may be run only once
```

**Data sources and pinning**
- **Universe.** Wikipedia's "List of S&P 500 companies" at page revision `1384572480`, set as `config.WIKI_REVISION`. This revision gives exactly the 503 names used in the project.
- **Prices.** yfinance. Yahoo revises history, so a fresh download will not be bit-identical. `data/prices_manifest.csv` records each ticker's date coverage and total log return in the project's original data, and `python -m data.manifest` lists any ticker whose data differs.
- **Steps 4–5** need SEC EDGAR filings and GPU scoring, which are not part of the quick reproduction. Set a contact in `SEC_USER_AGENT` (SEC fair-access policy), then run `python -m text.download_8k` and the PC scoring flow described in [text/README.md](text/README.md).

**Fresh-clone check (2026-12-04).** I cloned the repo into an empty directory and ran the commands above.
- **Prices.** 496 of 504 tickers matched the original data exactly. Yahoo no longer serves AES and TECH, SNDK's history changed, and 5 tickers have a few revised returns.
- **Tests.** 295 passed; 2 were skipped because they need the 8-K data.
- **Results.** Headline numbers moved only slightly:

| Metric (development period) | Committed | Fresh clone |
|---|---|---|
| Main strategy Sharpe (naive universe / entry-date filter) | 0.998 / 0.747 | 0.994 / 0.741 |
| Main strategy excess vs SPY (entry-date filter) | −3.5% | −3.6% |
| Variant 2 excess vs SPY (entry-date filter) | +2.4% | +1.9% |
| LightGBM weekly IC (t-stat) | 0.010 (1.60) | 0.011 (1.76) |
| LightGBM long-short Sharpe | 0.49 | 0.59 |

The signal-level numbers move the most, which is consistent with a signal this close to zero. None of the conclusions changes.

Missing marks no longer erase earlier returns. Carry the last known valuation forward and freeze positions while the supplied price is missing. A gap may reflect a halt or a missing quote. Confirmed exits need documented proceeds or delisting returns, which are unavailable here. A prefilled input cannot identify a halt during the loader’s five-day fill window.

New prediction caches use versioned names keyed by the price manifest, feature and label hashes, frozen spec, and exact fold calendars. The v3 cache also keys on model parameters and input dtypes. A hit must match the metadata, the SHA-256 of the Parquet bytes and the full expected date/ticker index. Mismatches stop the run. Legacy files are left intact.

The capstone guard applies at its entry point. The generic loader reads the entire table before filtering, and the default universe helper can request all dates. For this rerun a one-time date filter wrote a separate development snapshot to `data/cache/dev/`. The price file contains 2,253,066 rows from 2005-01-03 to 2024-10-31. The local manifest records SHA-256 hashes and date bounds. Only these isolated inputs feed the replay. The original archive and guard are unchanged. Separate accounts and access controls for restricted storage remain future work.

Selection charges 10 bp on gross traded notional. The overlay charges 10 bp on absolute exposure changes. Shifting the signal drops the first underlying return, including the initial selection charge, while the overlay charges entry. Same-day trades across layers are not netted, so costs can be overstated. Frozen rules remain unchanged.

Stock volatility labels exclude rows with filled prices in the next five sessions. This ex-post quality screen makes the evaluated sample unknowable in real time. Coverage has not been measured. The separate SPY volatility forecast (16.7% lower log-MSE) does not use this stock screen.

Local hash chains show consistency but cannot independently date the paper ledger. A future owner-approved job could publish only reviewed ledger commits to a dedicated remote and log the server timestamp and failures. No automatic push is enabled by this work.
