"""Daily pipeline: backfill-scrape -> append to panel -> train -> return top-N ranking.

Ties the IDX scraper (top-level ``scraper/`` package) to the alpha pipeline. Key design
choices:

- **Append, never rebuild.** New days are appended to the existing ``panel.parquet`` and
  de-duplicated on (date, ticker). We do NOT rebuild the panel from per-day JSON files,
  because those historical JSONs may not be present locally — rebuilding would wipe
  history. Appending is safe and idempotent.
- **Automatic backfill.** If the panel's last date is behind today, every missing weekday
  in between is scraped, so a gap (e.g. data ends 2026-07-02 but today is later) is filled.
- **Non-trading days are harmless.** IDX returns empty data for weekends/holidays; those
  days add no rows and never error. Ranking then reflects the last real trading day.

The scrape step imports ``curl_cffi`` lazily, so rebuild/train/rank work without the
optional ``[scrape]`` extra installed.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd

from idx_alpha.backtest.engine import backtest as run_backtest
from idx_alpha.config import load_config, resolve_data_path
from idx_alpha.data.load import load_panel
from idx_alpha.features.build import active_raw_features, feature_columns
from idx_alpha.model.persist import load_bundle, save_bundle
from idx_alpha.model.train import train
from idx_alpha.monitoring import build_reference
from idx_alpha.pipeline import run_clean, run_features
from idx_alpha.serving.ranking import generate_rankings
from idx_alpha.universe import add_tradeable_flag


def _ensure_scraper_importable() -> None:
    """Put the repo root on sys.path so the top-level ``scraper`` package imports
    even when idx_alpha is pip-installed (scraper is not part of the wheel)."""
    import sys

    from idx_alpha.config import project_root

    root = str(project_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _weekdays(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        if d.weekday() < 5:  # Mon-Fri
            yield d
        d += timedelta(days=1)


def scrape_day(day: dt.date, raw_dir: Path, debug: bool = False) -> list[dict]:
    """Fetch one day's stock summary, cache it to data/raw/idx_YYYYMMDD.json, return rows."""
    _ensure_scraper_importable()
    from scraper.idx_client import IDXClient  # lazy: needs curl_cffi ([scrape] extra)

    stamp = day.strftime("%Y%m%d")
    dest = Path(raw_dir) / f"idx_{stamp}.json"
    client = IDXClient(debug=debug)
    rows = client.get_stock_summary(stamp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows), encoding="utf-8")
    return rows or []


def _rows_to_panel(frames_rows: list[list[dict]]) -> pd.DataFrame | None:
    """Map raw IDX rows to the tidy 23-column schema via the scraper's cleaner."""
    _ensure_scraper_importable()
    from scraper.build_panel import clean

    frames = [pd.DataFrame(r) for r in frames_rows if r]
    if not frames:
        return None
    return clean(pd.concat(frames, ignore_index=True))


def scrape_and_append(
    cfg: dict,
    start: str | None = None,
    end: str | None = None,
    sleep: float = 1.0,
) -> pd.DataFrame:
    """Scrape [start..end] (default: last-panel-date+1 .. today) and append to the panel.

    Returns the updated panel. Existing history is preserved; (date, ticker) de-duplicated
    keeping the newest scrape.
    """
    raw_path = resolve_data_path(cfg["data"]["raw_path"])
    existing = load_panel(raw_path) if raw_path.exists() else None

    end_d = pd.Timestamp(end).date() if end else dt.date.today()
    if start:
        start_d = pd.Timestamp(start).date()
    elif existing is not None and len(existing):
        start_d = existing["date"].max().date() + timedelta(days=1)
    else:
        start_d = end_d

    if start_d > end_d:
        last = existing["date"].max().date() if existing is not None else "n/a"
        print(f"[scrape] panel already current (last date {last}); nothing to fetch.")
        return existing

    rows_all: list[list[dict]] = []
    n_err = 0
    for d in _weekdays(start_d, end_d):
        try:
            rows = scrape_day(d, raw_path.parent)
        except Exception as exc:  # noqa: BLE001 - one bad day must not abort the backfill
            n_err += 1
            print(f"[scrape] {d}: FAILED ({type(exc).__name__}: {exc}); skipping")
            time.sleep(sleep)
            continue
        if rows:
            rows_all.append(rows)
            print(f"[scrape] {d}: {len(rows)} stocks")
        else:
            print(f"[scrape] {d}: no trading (weekend/holiday)")
        time.sleep(sleep)
    if n_err:
        print(f"[scrape] {n_err} day(s) failed and were skipped; rerun to fill them.")

    new_panel = _rows_to_panel(rows_all)
    if new_panel is None or not len(new_panel):
        print("[scrape] no new trading rows; panel unchanged.")
        return existing

    new_panel["ticker"] = new_panel["ticker"].astype(str)
    if existing is not None:
        existing = existing.copy()
        existing["ticker"] = existing["ticker"].astype(str)
        combined = pd.concat([existing, new_panel], ignore_index=True)
    else:
        combined = new_panel
    combined = (
        combined.drop_duplicates(subset=["date", "ticker"], keep="last")
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    combined.to_parquet(raw_path, index=False)
    print(
        f"[panel]  {raw_path.name}: {len(combined):,} rows, "
        f"{combined['ticker'].nunique()} tickers, up to {combined['date'].max().date()}"
    )
    return combined


def run_daily(
    date: str | None = None,
    start: str | None = None,
    end: str | None = None,
    top_n: int = 10,
    do_scrape: bool = True,
    do_train: bool = True,
    cfg: dict | None = None,
) -> dict:
    """Run the daily flow and return the ranking dict from generate_rankings.

    ``date`` is a shortcut to scrape a single day (start = end = date).
    """
    if cfg is None:
        cfg = load_config()
    if date:
        start = end = date

    if do_scrape:
        scrape_and_append(cfg, start=start, end=end)

    cleaned = None
    if do_train:
        cleaned = run_clean(cfg)
        rf = active_raw_features(cfg)
        feats = run_features(cleaned=cleaned, cfg=cfg, raw_features=rf)
        res = train(feats, cfg, feature_cols=feature_columns(rf), use_mlflow=True)
        tr = add_tradeable_flag(cleaned, cfg)[["date", "ticker", "tradeable"]]
        bt = run_backtest(res.oos_predictions, cfg, tradeable=tr)
        ref = build_reference(feats, rf)
        metrics = {
            "mean_oos_rank_ic": res.mean_oos_rank_ic,
            "fold_ics": res.fold_ics,
            "backtest": bt.metrics,
        }
        path = save_bundle(res, cfg, rf, ref, metrics)
        res.oos_predictions.to_parquet(path / "oos_predictions.parquet", index=False)
        print(f"[train]  OOS rank-IC={res.mean_oos_rank_ic:.4f} | bundle -> {path}")

    if cleaned is None:
        cleaned_path = resolve_data_path(cfg["data"]["cleaned_path"])
        cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else run_clean(cfg)

    bundle = load_bundle(cfg=cfg)
    return generate_rankings(cleaned, bundle, cfg, top_n=top_n)
