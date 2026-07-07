"""Purged, embargoed, forward-chaining time-series cross-validation.

Standard K-fold leaks in financial ML because (a) folds are not ordered in time and
(b) a label at train day T uses returns up to T+k, which can overlap the validation
window. This splitter fixes both:

- **Forward-chaining:** training data for a fold is strictly in the past of that
  fold's validation window (expanding window).
- **Embargo/purge:** a gap of ``embargo_days`` (>= label horizon k) is removed between
  the end of training and the start of validation, so no training label's horizon
  overlaps the validation period.

Splits are defined on the ordered unique trading dates, then mapped back to row
positions, so all rows sharing a date always land in the same fold.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from idx_alpha.config import load_config


class PurgedTimeSeriesSplit:
    """Expanding-window CV with an embargo gap between train and validation.

    Parameters
    ----------
    n_splits : number of validation folds.
    embargo_days : trading days purged between train end and validation start.
        Must be >= the label horizon k.
    min_train_days : minimum number of trailing trading days before the first fold.
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_days: int = 5,
        min_train_days: int = 252,
    ):
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        self.n_splits = n_splits
        self.embargo_days = embargo_days
        self.min_train_days = min_train_days

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> PurgedTimeSeriesSplit:
        if cfg is None:
            cfg = load_config()
        cv = cfg["cv"]
        return cls(
            n_splits=int(cv["n_splits"]),
            embargo_days=int(cv["embargo_days"]),
            min_train_days=int(cv["min_train_days"]),
        )

    def split(self, dates: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_pos, val_pos) integer-position arrays.

        ``dates`` is a per-row Series of trading dates (row order preserved).
        """
        dates = pd.Series(pd.to_datetime(dates).to_numpy()).reset_index(drop=True)
        uniq = np.sort(dates.unique())
        n = len(uniq)
        if n <= self.min_train_days + self.n_splits:
            raise ValueError(
                f"Not enough trading days ({n}) for {self.n_splits} folds "
                f"with min_train_days={self.min_train_days}."
            )

        # Validation blocks: split the timeline AFTER the initial training window
        # into n_splits contiguous chunks.
        val_start_idx = self.min_train_days
        val_region = uniq[val_start_idx:]
        blocks = np.array_split(val_region, self.n_splits)

        date_arr = dates.to_numpy()
        for block in blocks:
            if len(block) == 0:
                continue
            v_start = block[0]
            v_end = block[-1]
            # Embargo: last `embargo_days` unique training dates before v_start
            # are purged.
            train_dates = uniq[uniq < v_start]
            if self.embargo_days > 0 and len(train_dates) > self.embargo_days:
                train_dates = train_dates[: -self.embargo_days]
            elif self.embargo_days > 0:
                train_dates = train_dates[:0]

            train_mask = np.isin(date_arr, train_dates)
            val_mask = (date_arr >= v_start) & (date_arr <= v_end)
            train_pos = np.flatnonzero(train_mask)
            val_pos = np.flatnonzero(val_mask)
            if len(train_pos) == 0 or len(val_pos) == 0:
                continue
            yield train_pos, val_pos

    def get_n_splits(self) -> int:
        return self.n_splits
