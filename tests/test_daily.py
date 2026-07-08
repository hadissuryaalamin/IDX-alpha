"""Tests for the daily append/backfill flow (network mocked -> runs in CI)."""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import pandas as pd

import idx_alpha.daily as daily
from idx_alpha.config import load_config


def _cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_path"] = str(tmp_path / "panel.parquet")
    return cfg


def _panel_row(ticker, date, close):
    prev = close - 1.0
    return {
        "date": pd.Timestamp(date),
        "ticker": ticker,
        "name": ticker,
        "prev_close": prev,
        "open": close,
        "first_trade": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "change": close - prev,
        "volume": 1e6,
        "value": 1e9,
        "frequency": 100.0,
        "foreign_buy": 0.0,
        "foreign_sell": 0.0,
        "listed_shares": 1e9,
        "tradeable_shares": 5e8,
        "weight_for_index": 0.01,
        "bid": close * 0.999,
        "bid_volume": 1e4,
        "offer": close * 1.001,
        "offer_volume": 1e4,
        "remarks": "--U-2130000000H111------------",
    }


def _seed(path, rows):
    pd.DataFrame(rows).to_parquet(path, index=False)


def _idx_raw_row(code, close, day):
    """A row shaped like the raw IDX GetStockSummary response."""
    return {
        "Date": day.strftime("%Y-%m-%dT00:00:00"),
        "StockCode": code,
        "StockName": code,
        "Previous": close - 1,
        "OpenPrice": close,
        "FirstTrade": close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Change": 1,
        "Volume": 1e6,
        "Value": 1e9,
        "Frequency": 100,
        "ForeignBuy": 0,
        "ForeignSell": 0,
        "ListedShares": 1e9,
        "TradebleShares": 5e8,
        "WeightForIndex": 0.01,
        "Bid": close * 0.999,
        "BidVolume": 1e4,
        "Offer": close * 1.001,
        "OfferVolume": 1e4,
        "Remarks": "--U-2130000000H111------------",
    }


def _fake_scraper(trading_rows_by_date):
    """Return a scrape_day stand-in: trading rows for known dates, [] otherwise."""

    def _scrape(day, raw_dir, debug=False):
        return trading_rows_by_date.get(day, [])

    return _scrape


def test_append_backfills_and_preserves_history(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    raw = Path(cfg["data"]["raw_path"])
    _seed(raw, [_panel_row("BBCA", "2026-07-01", 1005), _panel_row("BBCA", "2026-07-02", 1010)])

    trading = {
        dt.date(2026, 7, 3): [_idx_raw_row("BBCA", 1015, dt.date(2026, 7, 3))],
        dt.date(2026, 7, 7): [_idx_raw_row("BBCA", 1020, dt.date(2026, 7, 7))],
        # 2026-07-06 intentionally absent -> treated as holiday (empty)
    }
    monkeypatch.setattr(daily, "scrape_day", _fake_scraper(trading))

    out = daily.scrape_and_append(cfg, end="2026-07-07", sleep=0)
    dates = {str(d.date()) for d in out["date"].unique()}
    assert "2026-07-01" in dates  # history preserved
    assert {"2026-07-03", "2026-07-07"} <= dates  # gap backfilled
    assert "2026-07-06" not in dates  # holiday added nothing


def test_non_trading_day_is_noop(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    raw = Path(cfg["data"]["raw_path"])
    _seed(raw, [_panel_row("BBCA", "2026-07-02", 1010)])
    monkeypatch.setattr(daily, "scrape_day", _fake_scraper({}))  # every day empty

    out = daily.scrape_and_append(cfg, end="2026-07-03", sleep=0)
    assert len(out) == 1  # unchanged, no error


def test_per_day_error_is_skipped_not_fatal(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    raw = Path(cfg["data"]["raw_path"])
    _seed(raw, [_panel_row("BBCA", "2026-07-02", 1010)])

    def flaky(day, raw_dir, debug=False):
        if day == dt.date(2026, 7, 3):
            raise TimeoutError("simulated network failure")
        return [_idx_raw_row("BBCA", 1020, day)]

    monkeypatch.setattr(daily, "scrape_day", flaky)
    out = daily.scrape_and_append(cfg, start="2026-07-03", end="2026-07-07", sleep=0)
    dates = {str(d.date()) for d in out["date"].unique()}
    # 07-03 failed and was skipped, but the good days still landed.
    assert "2026-07-03" not in dates
    assert "2026-07-07" in dates


def test_idempotent_when_current(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    raw = Path(cfg["data"]["raw_path"])
    _seed(raw, [_panel_row("BBCA", "2026-07-07", 1020)])

    called = {"n": 0}

    def counting(day, raw_dir, debug=False):
        called["n"] += 1
        return []

    monkeypatch.setattr(daily, "scrape_day", counting)
    out = daily.scrape_and_append(cfg, end="2026-07-06", sleep=0)  # end before last date
    assert called["n"] == 0  # nothing fetched
    assert len(out) == 1
