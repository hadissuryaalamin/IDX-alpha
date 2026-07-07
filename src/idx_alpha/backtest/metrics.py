"""Backtest performance metrics.

All portfolio metrics operate on a series of per-rebalance (per-period) net returns,
where a "period" is one holding interval of length k trading days. Annualization uses
periods-per-year = trading_days_per_year / k.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def periods_per_year(trading_days_per_year: int, k: int) -> float:
    return float(trading_days_per_year) / float(k)


def sharpe(period_returns: pd.Series, ppy: float) -> float:
    r = pd.Series(period_returns).dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ppy))


def annualized_return(period_returns: pd.Series, ppy: float) -> float:
    r = pd.Series(period_returns).dropna()
    if len(r) == 0:
        return float("nan")
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth <= 0:
        return -1.0
    return growth ** (ppy / len(r)) - 1.0


def equity_curve(period_returns: pd.Series) -> pd.Series:
    r = pd.Series(period_returns).fillna(0.0)
    return (1.0 + r).cumprod()


def max_drawdown(period_returns: pd.Series) -> float:
    eq = equity_curve(period_returns)
    if len(eq) == 0:
        return float("nan")
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def hit_rate(period_returns: pd.Series) -> float:
    r = pd.Series(period_returns).dropna()
    if len(r) == 0:
        return float("nan")
    return float((r > 0).mean())


def rank_ic_series(preds: pd.DataFrame, pred_col: str, label_col: str, min_names: int) -> pd.Series:
    """Per-date Spearman rank-IC between pred and realized label."""
    ics: dict = {}
    for date, g in preds[["date", pred_col, label_col]].dropna().groupby("date", sort=True):
        if len(g) < min_names:
            continue
        r1 = g[pred_col].rank()
        r2 = g[label_col].rank()
        if r1.std() == 0 or r2.std() == 0:
            continue
        ics[date] = float(np.corrcoef(r1, r2)[0, 1])
    return pd.Series(ics, name="rank_ic").sort_index()


def summarize(
    period_returns: pd.Series,
    turnover_series: pd.Series,
    ic_series: pd.Series,
    trading_days_per_year: int,
    k: int,
) -> dict:
    """Assemble the headline metrics table (net-of-cost)."""
    ppy = periods_per_year(trading_days_per_year, k)
    return {
        "n_periods": int(pd.Series(period_returns).dropna().shape[0]),
        "mean_rank_ic": float(ic_series.mean()) if len(ic_series) else float("nan"),
        "ic_ir": (
            float(ic_series.mean() / (ic_series.std(ddof=1) + 1e-12))
            if len(ic_series) > 1
            else float("nan")
        ),
        "net_sharpe": sharpe(period_returns, ppy),
        "annualized_return": annualized_return(period_returns, ppy),
        "max_drawdown": max_drawdown(period_returns),
        "avg_turnover": float(pd.Series(turnover_series).dropna().mean())
        if len(turnover_series)
        else float("nan"),
        "hit_rate": hit_rate(period_returns),
    }
