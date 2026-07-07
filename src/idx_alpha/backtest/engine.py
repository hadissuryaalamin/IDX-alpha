"""Backtest engine: daily cross-sectional ranking -> portfolio -> net returns.

Takes out-of-sample predictions (date, ticker, pred, label) where ``label`` is the
realized k-day forward return produced leakage-safely by the label stage. It rebalances
on a non-overlapping schedule (every k trading days, matching the label horizon), forms
an equal-weight long/short (or long-only) decile portfolio from tradeable names, applies
transaction costs on turnover, and reports net-of-cost performance.

Because rebalances are spaced k days apart and each label is a k-day forward return, the
holding periods do not overlap, so compounding the per-period returns is valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from idx_alpha.backtest import metrics as M
from idx_alpha.config import load_config


@dataclass
class BacktestResult:
    period_returns: pd.Series  # net-of-cost, indexed by rebalance date
    gross_returns: pd.Series
    turnover: pd.Series
    equity: pd.Series
    ic_series: pd.Series
    metrics: dict
    n_names: pd.Series


def _weights_for_date(
    g: pd.DataFrame, long_q: float, short_q: float, mode: str
) -> dict[str, float]:
    """Equal-weight decile weights keyed by ticker for one rebalance date."""
    g = g.sort_values("pred")
    n = len(g)
    n_side = max(1, int(np.floor(n * long_q)))
    longs = g.iloc[-n_side:]["ticker"].tolist()
    weights: dict[str, float] = {t: 1.0 / len(longs) for t in longs}
    if mode == "long_short":
        n_short = max(1, int(np.floor(n * short_q)))
        shorts = g.iloc[:n_short]["ticker"].tolist()
        for t in shorts:
            weights[t] = weights.get(t, 0.0) - 1.0 / len(shorts)
    return weights


def backtest(
    predictions: pd.DataFrame,
    cfg: dict | None = None,
    tradeable: pd.DataFrame | None = None,
    cost_bps: float | None = None,
) -> BacktestResult:
    """Run the long/short decile backtest on OOS predictions.

    Parameters
    ----------
    predictions : columns date, ticker, pred, label (label = realized k-day return).
    tradeable : optional (date, ticker, tradeable) mask; non-tradeable names dropped.
    cost_bps : override round-trip cost in bps (defaults to config).
    """
    if cfg is None:
        cfg = load_config()
    bt = cfg["backtest"]
    k = int(bt["rebalance_horizon_k"])
    long_q = float(bt["long_quantile"])
    short_q = float(bt["short_quantile"])
    mode = bt["mode"]
    if cost_bps is None:
        cost_bps = float(bt["cost_bps_roundtrip"])
    cost_rate = cost_bps / 1e4
    min_names = int(cfg["model"]["min_names_per_day"])

    df = predictions.dropna(subset=["pred", "label"]).copy()
    if tradeable is not None:
        df = df.merge(tradeable, on=["date", "ticker"], how="left")
        df = df[df["tradeable"].fillna(False)]

    all_dates = np.sort(df["date"].unique())
    rebal_dates = all_dates[::k]  # non-overlapping holding periods

    prev_w: dict[str, float] = {}
    per_ret, gross_ret, turn, nnames = {}, {}, {}, {}
    for d in rebal_dates:
        g = df[df["date"] == d]
        if len(g) < min_names:
            continue
        w = _weights_for_date(g, long_q, short_q, mode)
        label_map = dict(zip(g["ticker"], g["label"], strict=False))
        gross = sum(wt * label_map.get(t, 0.0) for t, wt in w.items())

        names = set(w) | set(prev_w)
        one_way = 0.5 * sum(abs(w.get(t, 0.0) - prev_w.get(t, 0.0)) for t in names)
        net = gross - one_way * cost_rate

        d_ts = pd.Timestamp(d)
        gross_ret[d_ts] = gross
        per_ret[d_ts] = net
        turn[d_ts] = one_way
        nnames[d_ts] = len(w)
        prev_w = w

    per_ret = pd.Series(per_ret).sort_index()
    gross_ret = pd.Series(gross_ret).sort_index()
    turn = pd.Series(turn).sort_index()
    nnames = pd.Series(nnames).sort_index()
    equity = M.equity_curve(per_ret)
    ic_series = M.rank_ic_series(df, "pred", "label", min_names)
    summary = M.summarize(per_ret, turn, ic_series, int(bt["trading_days_per_year"]), k)

    return BacktestResult(
        period_returns=per_ret,
        gross_returns=gross_ret,
        turnover=turn,
        equity=equity,
        ic_series=ic_series,
        metrics=summary,
        n_names=nnames,
    )
