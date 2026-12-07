"""Expanding-window walk-forward evaluation with a purge gap.

A label at date t looks ``horizon`` trading days ahead, so training rows within
``horizon`` days of the test window would leak test-period prices. They're dropped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from market_analysis.dataset import feature_columns
from market_analysis.models.base import SignalModel


@dataclass(frozen=True)
class Fold:
    train_end: pd.Timestamp  # last training date (inclusive)
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_splits(
    dates: pd.DatetimeIndex, min_train: int = 756, test_size: int = 126, purge: int = 5
) -> Iterator[Fold]:
    dates = pd.DatetimeIndex(sorted(set(dates)))
    start = min_train + purge
    while start < len(dates):
        end = min(start + test_size, len(dates)) - 1
        yield Fold(dates[start - purge - 1], dates[start], dates[end])
        start = end + 1


def run_walk_forward(
    panel: pd.DataFrame,
    model_factory: Callable[[], SignalModel],
    horizon: int = 5,
    min_train: int = 756,
    test_size: int = 126,
) -> pd.DataFrame:
    """Out-of-sample predictions for every test row across all folds."""
    features = feature_columns(panel)
    dates = panel.index.get_level_values("date")
    out = []
    for fold in walk_forward_splits(dates.unique(), min_train, test_size, purge=horizon):
        train = panel[(dates <= fold.train_end) & panel["label"].notna()]
        test = panel[(dates >= fold.test_start) & (dates <= fold.test_end)]
        if train.empty or test.empty:
            continue
        model = model_factory().fit(train[features], train["label"].astype(int))
        proba = model.predict_proba(test[features])
        res = test[["label", "fwd_return", "close"]].copy()
        res[["p_sell", "p_hold", "p_buy"]] = proba
        res["fold_start"] = fold.test_start
        out.append(res)
    if not out:
        raise ValueError(
            f"not enough history for walk-forward: need > {min_train + horizon} dates, have {dates.nunique()}"
        )
    preds = pd.concat(out)
    preds["signal"] = np.argmax(preds[["p_sell", "p_hold", "p_buy"]].to_numpy(), axis=1)
    return preds
