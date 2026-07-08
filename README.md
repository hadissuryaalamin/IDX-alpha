# IDX Cross-Sectional Alpha System

An end-to-end ML system that, each trading day, ranks Indonesia Stock Exchange (IDX)
equities by predicted 5-day forward return, backtests that ranking as a long-short (or
long-only) decile portfolio with realistic liquidity filters and transaction costs, and
serves today's ranking through a small API.

> **This is a portfolio project for an ML Engineering role.** The engineering *around*
> the model — leakage-safe validation, data contracts, tests, CI, reproducibility,
> tracking, serving and monitoring — is the deliverable. The model itself is a plain
> LightGBM. The goal is a **modest, honestly-measured** edge inside a rigorous system,
> not a big backtest number.

## TL;DR results (honest)

Trained under purged, embargoed cross-validation on 2020-07 → 2026-07 (976 tickers,
1.23M rows). All portfolio numbers are **out-of-sample and net of cost**, on the
liquidity-filtered universe (median ~257 tradeable names/day).

| Model | OOS rank-IC | Net Sharpe @25bps | Net Sharpe @100bps | Turnover |
|---|---|---|---|---|
| Base (momentum + flow) | 0.021 | 2.02 | 0.40 | 1.26 |
| **Wide (+ liquidity + microstructure)** | **0.045** | **3.12** | **1.62** | **1.11** |

**Read the [Limitations](#limitations--regime-dependence) section before believing the
Sharpe.** A net Sharpe of 3 on Indonesian mid-caps is *not* a deployable edge at face
value — it is highly sensitive to the cost assumption, assumes frictionless shorting
that IDX does not really offer, is capacity-constrained, and is concentrated in the 2023
regime. The rank-IC (~0.045) is the honest measure of predictive skill; the eye-catching
Sharpe is what a *frictionless, in-sample-cost* backtest reports, and it degrades quickly
under realistic frictions.

## Architecture

```
raw panel.parquet
      │  load  ──────────────────────────────  src/idx_alpha/data/load.py
      ▼
  contracts (pandera)  ─────────────────────── src/idx_alpha/data/contracts.py
      │  clean (zero/sentinel prices, splits, remarks)   data/clean.py, remarks.py
      ▼
  cleaned panel  ─── universe liquidity filter ── src/idx_alpha/universe.py
      │  features (PIT): momentum, flow, liquidity, microstructure
      │                                          src/idx_alpha/features/*
      ▼
  feature matrix + forward-return label (labels.py)
      │  purged + embargoed CV (cv.py)
      ▼
  LightGBM (model/train.py) ── MLflow tracking ── mlruns/
      │  out-of-sample daily rankings
      ▼
  backtest engine + metrics (backtest/*)  ⇄  honesty gate (evaluate.py)
      │
      ▼
  model bundle (model/persist.py) ── FastAPI (serving/api.py) + drift (monitoring.py)
```

One command reproduces each stage — see [Reproduce](#reproduce).

## Correctness & anti-leakage (the important part)

Financial ML is mostly a fight against subtle lookahead. Six invariants are enforced
throughout and protected by tests:

1. **Point-in-time features.** A feature for (day T, ticker) uses only data up to and
   including the close of T. The signature test `tests/test_leakage.py` asserts this
   *byte-for-byte*: it snapshots feature rows for a date T, randomizes **all** data on
   days after T, rebuilds, and asserts the T-features are identical.
2. **Forward-looking labels only, verified independently.** The label is the realized
   T→T+k close-to-close return; a test recomputes it from first principles and asserts
   equality.
3. **No cross-sectional leakage.** All standardization is a z-score computed *within
   each date's cross-section* — never a global scaler fit across time.
4. **Purged + embargoed CV.** Training folds are strictly in the past of each validation
   block, with an embargo gap ≥ the label horizon k, so no training label's forward
   window overlaps the validation period (López de Prado style). No random K-fold.
5. **Liquidity filter before any position.** Only names passing the §Universe filter can
   be held.
6. **Costs always on.** Every headline number is net of transaction costs on turnover;
   gross is reported only alongside net for cost-sensitivity.

Split-safety note: because `change == close - prev_close` exactly and IDX adjusts
`prev_close` on corporate-action days, the same-row `close/prev_close - 1` is already the
split-safe economic daily return. All returns compound from this, so momentum and labels
are correct across splits without fragile split reconstruction.

## Universe, liquidity & cost assumptions

A name is **tradeable on day T** only if, over a trailing 21-day window, all hold
(config-driven in `config/config.yaml`):

- median daily turnover (`value`) ≥ **1e9 IDR** — filters names too thin to trade;
- fraction of non-zero-volume days ≥ **0.8** — filters names that barely trade;
- close price ≥ **Rp 50** — avoids penny / "gocap" names pinned at the price floor.

This cuts the 976-ticker panel to a median of ~257 tradeable names/day. **Costs:** a
round-trip **25 bps** default is charged on one-way turnover each rebalance (IDX levy +
brokerage + a spread allowance). 25 bps is *optimistic* for mid-caps; the results include
a sweep up to 150 bps precisely because this assumption is load-bearing.

## Results in detail

Cost sensitivity of the wide long-short decile portfolio (OOS, 2021-07 → 2026-06,
237 non-overlapping 5-day periods):

| Round-trip cost | Net Sharpe | Ann. return | Max DD | Hit rate |
|---|---|---|---|---|
| 0 bps | 3.62 | +156% | −17% | 0.72 |
| 25 bps | 3.12 | +124% | −17% | 0.69 |
| 50 bps | 2.62 | +96% | −19% | 0.68 |
| 100 bps | 1.62 | +50% | −22% | 0.62 |
| 150 bps | 0.62 | +14% | −30% | 0.57 |

Long-only top-decile (25 bps): Sharpe 1.29, ann. return +41%, but max drawdown −42%.

Per-year net return (long-short, 25 bps): 2021 +38%, 2022 +72%, **2023 +260%**,
2024 +99%, 2025 +121%, 2026 (partial) +31%. The 2023 spike shows the edge is **regime
concentrated**, not a steady stream.

**Key finding — rank-IC and decile Sharpe diverge.** Dropping the 5-day reversal feature
sends the overall rank-IC to ≈ 0.001 while the decile long-short Sharpe stays ≈ 2. The
profit is not broad ranking accuracy across all names; it is concentrated in the *tails*
(a low-volatility / illiquidity effect in the extreme deciles). This is why a small IC
coexists with a large decile spread — and a reason to trust the modest IC over the
flashy Sharpe.

Feature importances (wide model) spread across liquidity (`adv`, `turnover_ratio`,
`amihud`), microstructure (`spread`, `quote_imbalance`) and momentum — i.e. the added
Phase-6 features carry real, independent signal, and lifted OOS rank-IC from 0.021 to
0.045 with every CV fold positive.

## Limitations & regime-dependence

- **The headline Sharpe overstates deployable performance.** It halves by 50 bps and
  is marginal by 100 bps. Realistic IDX mid-cap costs (spread + market impact on ~28
  names traded at 1.1× book/period) plausibly sit in the 50-150 bps range.
- **Shorting is assumed frictionless.** Stock borrow on IDX is limited and costly; the
  long-short book is not realistically implementable at this size. The long-only variant
  is more honest but carries deep (−42%) drawdowns.
- **Capacity is small.** ~28 mid-cap names per side at high turnover implies limited
  capital before the strategy moves its own prices.
- **Regime concentration.** 2020-2026 spans COVID, a commodity boom, and rate cycles;
  the return is concentrated in 2023. The edge may not persist out of sample.
- **Survivorship-lite label.** Names delisting within the 5-day horizon yield a NaN label
  and are dropped, a mild optimistic bias.
- **Drift monitor is a trend tool.** Single-day PSI vs a multi-year reference is noisy;
  intended use is watching the trend, not a single day's value.

Stated plainly: this is a **rigorously engineered pipeline around a modest (~0.045
rank-IC) signal**, not a money printer.

## Reproduce

Requires **Python 3.13+**.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

dvc pull                # fetch data/raw/panel.parquet (configure a DVC remote first)

idx-alpha clean         # raw -> cleaned parquet (contracts enforced)
idx-alpha features      # cleaned -> point-in-time feature matrix
idx-alpha evaluate      # out-of-sample rank-IC per feature (the honesty gate)
idx-alpha train         # purged-CV training + backtest + MLflow + persist model bundle
idx-alpha backtest      # net-of-cost metrics across a cost sweep
idx-alpha rank          # print today's ranking from the persisted model
idx-alpha serve         # launch the API (see below)

pytest                  # full suite; leakage + backtest tests included
ruff check . && ruff format --check .
mlflow ui --backend-store-uri file:./mlruns   # browse tracked runs
```

### API

```bash
idx-alpha serve         # uvicorn on 127.0.0.1:8000
```

- `GET /health` — liveness + model-loaded flag.
- `GET /model/info` — model metadata + headline metrics.
- `GET /rankings/latest?top_n=50` — today's ranked list as JSON.
- `GET /drift` — per-feature PSI drift for the latest cross-section.

**Retraining schedule.** Labels use a 5-day horizon and features use ≤63-day windows;
retrain weekly (or when `/drift` shows sustained PSI ≥ 0.25 on core features), then
restart the service to reload the bundle.

## Repository layout

```
src/idx_alpha/
  config.py            # YAML config loader (no magic numbers in code)
  data/                # load, contracts (pandera), clean, remarks parser
  features/            # momentum, flow, liquidity, microstructure, build
  labels.py            # leakage-safe forward returns
  universe.py          # per-day tradeable liquidity filter
  cv.py                # purged + embargoed time-series splits
  model/               # LightGBM training (MLflow) + bundle persistence
  backtest/            # engine (ranking->portfolio->net returns) + metrics
  evaluate.py          # out-of-sample rank-IC (honesty gate)
  monitoring.py        # PSI feature-drift
  serving/             # ranking generation + FastAPI app
  cli.py               # one entrypoint for the whole pipeline
tests/                 # contracts, clean, features, leakage, model, backtest, serving
config/config.yaml     # all tunables
.github/workflows/     # CI: ruff + pytest on every push
```

## Tech stack

Python 3.13, pandas / numpy / pyarrow, LightGBM (no deep learning), scikit-learn,
pandera (contracts), MLflow (local file backend), FastAPI + uvicorn (serving),
DVC (data versioning), ruff + pytest + pytest-cov, GitHub Actions (CI).

## Daily live pipeline (optional)

The `scraper/` package fetches the IDX daily Stock Summary (the same source the
historical `panel.parquet` was built from) and the `idx-alpha daily` command chains
scrape → rebuild panel → retrain → print today's top-N.

```bash
pip install -e ".[scrape]"          # adds curl_cffi + tenacity
idx-alpha daily                      # backfill last_date+1..today -> append -> train -> top 10
idx-alpha daily --top-n 20           # more names
idx-alpha daily --date 2026-07-03    # scrape just one day
idx-alpha daily --start 2026-07-03 --end 2026-07-10   # explicit backfill range
idx-alpha daily --no-train           # scrape + append only, reuse existing model
idx-alpha daily --no-scrape          # just retrain + rank from the current panel
```

**How it works (append, not rebuild).** `daily` reads the current `panel.parquet`, scrapes
every missing weekday from its last date up to today, maps IDX fields to the exact
23-column schema, and **appends** the new rows (de-duplicated on date+ticker). It never
rebuilds the panel from per-day JSON files, so your history is safe even if you don't keep
the ~1,500 daily JSONs. If your data ends before today, the gap is filled automatically.
Then the normal pipeline (clean → features → purged-CV train → rank) runs unchanged.

**Non-trading days are safe.** IDX returns empty data for weekends/holidays; those days add
no rows and never error — the ranking simply reflects the last real trading day.

**Fault-tolerant backfill.** If a single day's fetch fails (timeout / HTTP error) it is
logged and skipped rather than aborting the whole run; re-running fills any skipped days.

**Timing.** IDX publishes the summary only after market close, so run this in the evening
(WIB). The newest k days have no forward label yet — they are used for prediction only,
never training, so this is leakage-safe.

**Scheduling (manual).** To run it automatically, point Windows Task Scheduler at:
`idx-alpha daily` with "Start in" set to the repo folder, triggered daily in the evening.

**Caveats.** The scraper uses a browser-impersonating client to pass Cloudflare — ensure
this is consistent with IDX's Terms of Service, and keep the built-in request delay. The
top-N list is a research output, **not** investment advice; recall the edge is modest
(rank-IC ≈ 0.045) and highly cost-sensitive.
