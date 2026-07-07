# IDX Cross-Sectional Alpha System — Build Plan

> Plan for Claude Code. Build this incrementally, phase by phase. **Do not skip
> ahead.** Each phase has acceptance criteria — a phase is "done" only when its
> criteria pass. Prefer a thin end-to-end slice early over a wide-but-broken one.

---

## 0. Goal & framing

Build an **end-to-end ML system** that, each trading day, ranks IDX stocks by
predicted forward return, backtests that ranking as a long-short (or long-only)
portfolio, and serves today's ranking via an API.

This is a **portfolio project for an ML Engineer role**, so the *engineering
around the model* is the deliverable, not the alpha. Priorities, in order:

1. **Correctness** — no lookahead/leakage, realistic costs & liquidity filters.
2. **Engineering rigor** — data contracts, tests, CI, reproducibility, MLOps.
3. **Modest, honestly-measured signal** — a small real edge beats a fake large one.

Do **not** over-engineer the model. LightGBM only. No deep learning.

---

## 1. The data (already provided)

Single file: `data/raw/panel.parquet` — daily EOD panel for IDX equities.

- **Shape:** ~1,226,991 rows × 23 cols
- **Coverage:** 2020-07-01 → 2026-07-02, 1,440 trading days, 976 tickers
- **Grain:** one row per (`date`, `ticker`)
- **Survivorship:** IPOs and delistings ARE included (some tickers have <40 days
  of history). Do not assume a fixed universe.

### Schema

| column | dtype | meaning / notes |
|---|---|---|
| `date` | datetime | trading day |
| `ticker` | str | IDX code, e.g. `BBCA` |
| `name` | str | company name |
| `prev_close` | float | previous close (use with `close` to detect splits) |
| `open` | float | opening price — **often 0.0** (no opening print) |
| `first_trade` | float | first trade price — **often 0.0** |
| `high` | float | can be 0.0 on no-trade days |
| `low` | float | can be 0.0 on no-trade days |
| `close` | float | closing price — never null/zero in data |
| `change` | float | `close - prev_close` |
| `volume` | float | shares traded — **~11.3% of rows are 0** (no trade) |
| `value` | float | turnover in IDR (≈ volume × VWAP) |
| `frequency` | float | number of trades |
| `foreign_buy` | float | foreign buy volume — non-zero in ~46% of rows |
| `foreign_sell` | float | foreign sell volume |
| `listed_shares` | float | total listed shares |
| `tradeable_shares` | float | free-float proxy (use for float, liquidity) |
| `weight_for_index` | float | index weight proxy |
| `bid` / `bid_volume` | float | best bid + size at close (0 when no quote) |
| `offer` / `offer_volume` | float | best offer + size at close (0 when no quote) |
| `remarks` | str | IDX special-notation code string (see below) |

### Known data quirks — handle these explicitly in the cleaning layer

- **Zero-volume days (~11%)**: no trade. `open/high/low/first_trade` may be 0.
  Treat price fields of 0 as *missing*, not as a real price. `close` is still
  carried forward and is valid.
- **`open`/`first_trade` == 0** even on some trade days → treat 0 as missing;
  do not compute open-to-close returns off a 0 open.
- **Splits / corp actions**: infer from large `prev_close` vs `close` gaps that
  aren't explained by `change`. `remarks` may also flag them.
- **`remarks`** is a fixed-width coded string (IDX special notation). Parse
  defensively: extract flags you can validate, ignore the rest. Do NOT hard-fail
  on unknown codes. Treat parsing as best-effort feature extraction.
- **Illiquid names**: many small-caps are effectively untradeable. The liquidity
  filter (see §5) is mandatory, not optional.

---

## 2. Tech stack

- Python 3.11+, `pyproject.toml`, package name `idx_alpha`.
- Core: `pandas`, `numpy`, `pyarrow`, `lightgbm`, `scikit-learn`.
- Validation: `pandera` (data contracts).
- Tracking: `mlflow` (local file backend).
- Serving: `fastapi` + `uvicorn`.
- Data versioning: `dvc` (track `data/raw/panel.parquet`; keep it out of git).
- Tooling: `ruff` (lint+format), `pytest`, `pytest-cov`.
- CI: GitHub Actions running ruff + pytest on every push.

Keep all tunable params in `config/config.yaml`. No magic numbers in code.

---

## 3. Repository structure

```
idx-alpha/
├── README.md
├── pyproject.toml
├── .github/workflows/ci.yml
├── dvc.yaml / .dvc/           # DVC tracking for data/raw
├── config/config.yaml
├── data/
│   ├── raw/panel.parquet      # DVC-tracked, git-ignored
│   └── processed/             # cleaned panel + feature store (git-ignored)
├── src/idx_alpha/
│   ├── data/
│   │   ├── load.py            # read raw parquet
│   │   ├── clean.py           # zero-volume, split detection, corp actions
│   │   ├── remarks.py         # defensive remarks parser
│   │   └── contracts.py       # Pandera schemas for raw + cleaned + features
│   ├── features/
│   │   ├── momentum.py        # returns, momentum, reversal, volatility
│   │   ├── flow.py            # foreign flow features
│   │   ├── liquidity.py       # ADV, turnover, float-adjusted liquidity
│   │   ├── microstructure.py  # bid/offer spread & imbalance
│   │   └── build.py           # assemble point-in-time feature matrix
│   ├── labels.py              # forward returns (leakage-safe)
│   ├── universe.py            # tradeable universe per day (liquidity filter)
│   ├── cv.py                  # purged + embargoed time-series splits
│   ├── model/train.py         # LightGBM training + MLflow logging
│   ├── backtest/
│   │   ├── engine.py          # ranking → portfolio → returns, with costs
│   │   └── metrics.py         # IC, rank-IC, Sharpe, turnover, drawdown
│   └── serving/api.py         # FastAPI: today's ranking
├── tests/
│   ├── test_contracts.py
│   ├── test_clean.py
│   ├── test_features.py
│   ├── test_leakage.py        # ← the critical one, see §6
│   └── test_backtest.py
└── notebooks/                 # EDA only, never pipeline logic
```

---

## 4. Correctness invariants (NON-NEGOTIABLE)

These protect the integrity of the whole project. Every phase must respect them.

1. **Point-in-time features.** A feature for (date T, ticker) may use information
   only up to and including the close of day T. Never day T+1 or later.
2. **Forward-looking labels only.** Label = return from T→T+k, computed on
   *tradeable* prices (close-to-close is fine for EOD; be explicit).
3. **No cross-sectional leakage.** Any normalization/standardization must be done
   *within each date* (cross-section) using only that date's data — never a
   global scaler fit across the whole panel.
4. **Purged + embargoed CV.** Train/validation folds must be separated in time
   with a gap ≥ label horizon `k` to prevent overlap leakage (López de Prado
   style). No random K-fold.
5. **Liquidity filter before backtest.** Only trade names passing the §5 filter.
6. **Costs always on.** Every reported backtest number includes transaction costs
   and (optionally) slippage. Never report a gross-only Sharpe as the headline.

If any phase would violate these, stop and flag it rather than proceeding.

---

## 5. Tradeable universe & costs (define once, reuse everywhere)

Put these in `config.yaml` and implement in `universe.py`:

- **Liquidity filter** (a name is tradeable on day T if, over a trailing window):
  - median daily `value` (IDR turnover) ≥ threshold (e.g. 1e9 IDR), AND
  - fraction of non-zero-volume days ≥ threshold (e.g. 0.8), AND
  - price ≥ a floor (avoid gocap/penny names, e.g. ≥ Rp 50).
  - Make all thresholds config-driven; the exact values are tunable.
- **Costs:** round-trip cost in bps (config, default e.g. 20–30 bps to reflect
  IDX fees + spread). Apply on turnover each rebalance.

Document these choices in the README with a one-line justification each.

---

## 6. The leakage test (write this early — it's the signature test)

In `tests/test_leakage.py`:

> **Invariant:** mutating any data on day T+1…end must NOT change any feature
> value computed for day T.

Implementation sketch:
1. Build features on the full panel → snapshot feature rows for some date T.
2. Corrupt all rows with `date > T` (e.g. randomize prices/volume).
3. Rebuild features → assert feature rows for date T are byte-for-byte identical.

Also add a label-alignment test: assert the label for (T, ticker) equals the
realized T→T+k return computed independently. Most candidates never write these;
they are what make the project credible to a finance-literate reviewer.

---

## 7. Build phases (in order, with acceptance criteria)

### Phase 1 — Skeleton + CI

- Scaffold repo, `pyproject.toml`, ruff config, one dummy test.
- `data/load.py` reads `panel.parquet` → DataFrame.
- GitHub Actions runs ruff + pytest.
- **Done when:** CI is green and `load.py` loads the panel.

### Phase 2 — Data contracts + cleaning

- Pandera schema for the raw panel (types, ranges, allowed nulls) in
  `contracts.py`.
- `clean.py`: mark zero-volume no-trade days, convert 0 price fields to NaN,
  detect splits from `prev_close`/`close`, adjust prices for splits.
- `remarks.py`: defensive parser returning a small set of validated flags.
- Cleaned panel passes a stricter cleaned-schema contract.
- Tests in `test_clean.py` and `test_contracts.py`.
- **Done when:** raw→cleaned pipeline runs, both contracts pass, tests green.

### Phase 3 — Minimal features + labels + purged CV (the honesty gate)

- `momentum.py`: a few features only (e.g. 21-day & 63-day return, 21-day vol).
- `flow.py`: one foreign-flow feature (e.g. net foreign flow / turnover, 5-day).
- Cross-sectional standardization *within each date*.
- `labels.py`: forward k-day close-to-close return (config `k`, default 5).
- `cv.py`: purged + embargoed splits.
- `test_leakage.py` (§6) passing.
- Compute **rank-IC** of features vs label on validation folds.
- **Done when:** you have ONE honestly-validated rank-IC number. If it's ~0,
  that's a finding — report it, don't hide it. Do not proceed to modeling by
  tuning until leakage tests pass.

### Phase 4 — Model + MLflow

- `model/train.py`: LightGBM regressor on the feature matrix, trained under
  purged CV; predict cross-sectional rank each day.
- Log params, metrics (rank-IC per fold), and artifacts to MLflow.
- **Done when:** a trained model produces daily rankings, runs tracked in MLflow.

### Phase 5 — Backtest (the number that finally means something)

- `universe.py`: apply the §5 liquidity filter per day.
- `backtest/engine.py`: rank → form portfolio (e.g. long top decile, short
  bottom decile OR long-only top decile), rebalance at horizon `k`, apply costs.
- `backtest/metrics.py`: rank-IC, Sharpe (net), annualized return, max drawdown,
  turnover, hit rate.
- `test_backtest.py`: sanity checks (e.g. zero-cost zero-signal ≈ 0 return;
  costs strictly reduce net return; no future dates used).
- **Done when:** a net-of-cost equity curve + metrics table is produced and the
  backtest tests pass.

### Phase 6 — Widen features + iterate

- Add `liquidity.py`, `microstructure.py` (bid/offer spread & imbalance), more
  flow features. Re-evaluate rank-IC and backtest each time.
- Keep a short experiment log (MLflow + a markdown table in README).
- **Done when:** feature set is documented and the best config is recorded.

### Phase 7 — Serving + monitoring

- `serving/api.py`: FastAPI endpoint returning today's ranking (load latest
  cleaned data → build features → model → ranked list as JSON).
- A simple drift check (e.g. feature-distribution shift vs training window) and a
  documented retraining schedule.
- **Done when:** `GET /rankings/latest` returns a ranked list and README explains
  how to run the API and retrain.

---

## 8. README requirements (part of the deliverable)

The README is graded as much as the code. It must include:

- One-paragraph problem statement and an **honest** results summary (net Sharpe,
  rank-IC, turnover) — no alpha hype.
- A "Correctness & anti-leakage" section explaining the purged CV and the leakage
  test. This is the differentiator; make it prominent.
- Universe/liquidity/cost assumptions with justifications.
- A "Limitations & regime-dependence" section (2020–2026 spans COVID and multiple
  regimes; state that edge may not persist). Honesty here reads as senior.
- How to reproduce: setup, `dvc pull`, run pipeline, run backtest, run API.

---

## 9. Definition of done (whole project)

- CI green; tests (incl. leakage + backtest) passing with meaningful coverage.
- One command (or documented sequence) reproduces: clean → features → train →
  backtest → metrics.
- API serves a live ranking.
- README tells an honest, well-engineered story.

Remember: a modest signal wrapped in a rigorous, reproducible, well-tested system
is the win. Optimize for that, not for a big backtest number.
