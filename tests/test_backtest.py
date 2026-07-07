"""Backtest engine sanity checks (§5 acceptance)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from idx_alpha.backtest.engine import backtest
from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.universe import add_tradeable_flag


def _cfg(mode="long_short"):
    cfg = copy.deepcopy(load_config())
    cfg["backtest"]["mode"] = mode
    cfg["model"]["min_names_per_day"] = 10
    return cfg


def _preds(n_dates=60, n_names=40, seed=0, label_fn=None, pred_fn=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    rows = []
    for d in dates:
        for j in range(n_names):
            label = label_fn(d, j, rng) if label_fn else rng.normal()
            pred = pred_fn(d, j, rng, label) if pred_fn else rng.normal()
            rows.append({"date": d, "ticker": f"T{j:02d}", "pred": pred, "label": label})
    return pd.DataFrame(rows)


def test_zero_signal_long_short_is_zero_with_no_cost():
    # Label identical across tickers within a date -> long minus short cancels exactly.
    preds = _preds(
        label_fn=lambda d, j, rng: float(hash((d, 0)) % 100) / 100.0,
        pred_fn=lambda d, j, rng, label: rng.normal(),
    )
    res = backtest(preds, _cfg("long_short"), cost_bps=0.0)
    assert np.allclose(res.period_returns.to_numpy(), 0.0, atol=1e-12)


def test_costs_strictly_reduce_net_return():
    preds = _preds(seed=1)
    free = backtest(preds, _cfg(), cost_bps=0.0)
    costed = backtest(preds, _cfg(), cost_bps=50.0)
    assert costed.turnover.mean() > 0
    assert costed.period_returns.sum() < free.period_returns.sum()
    # Gross returns are identical; only costs differ.
    assert np.allclose(free.gross_returns.to_numpy(), costed.gross_returns.to_numpy())


def test_perfect_prediction_is_positive():
    # pred == label -> longs are the highest-label names -> positive gross every period.
    preds = _preds(seed=2, pred_fn=lambda d, j, rng, label: label)
    res = backtest(preds, _cfg(), cost_bps=0.0)
    assert (res.gross_returns > 0).all()
    assert res.metrics["mean_rank_ic"] > 0.99


def test_no_future_dates_used():
    preds = _preds(seed=3)
    res = backtest(preds, _cfg(), cost_bps=10.0)
    pred_dates = set(pd.to_datetime(preds["date"].unique()))
    assert set(res.period_returns.index).issubset(pred_dates)
    assert res.period_returns.index.max() <= max(pred_dates)


def test_metrics_keys_present():
    preds = _preds(seed=4)
    res = backtest(preds, _cfg(), cost_bps=25.0)
    for key in [
        "n_periods",
        "mean_rank_ic",
        "net_sharpe",
        "annualized_return",
        "max_drawdown",
        "avg_turnover",
        "hit_rate",
    ]:
        assert key in res.metrics


def test_universe_filter_flags_and_is_pit(wide_panel):
    cfg = load_config()
    flagged = add_tradeable_flag(clean_panel(wide_panel), cfg)
    assert "tradeable" in flagged.columns
    # Early rows (before the liquidity window fills) are not tradeable.
    early = np.sort(flagged["date"].unique())[:5]
    assert not flagged[flagged["date"].isin(early)]["tradeable"].any()
    # Some names become tradeable later (the fixture is liquid).
    assert flagged["tradeable"].any()
