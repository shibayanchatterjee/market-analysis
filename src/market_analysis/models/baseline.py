"""Rule-based trend + momentum score: the floor any learned model has to beat."""

from __future__ import annotations

import numpy as np
import pandas as pd

RULES = ["dist_sma_200", "sma_50_200", "ret_60", "macd_hist"]


class TrendMomentumBaseline:
    """Votes from four signs: price above its 200-day average, the 50-day above
    the 200-day, positive 60-day return, positive MACD histogram.

    With z = votes/4, P(Buy)=max(z,0), P(Sell)=max(-z,0), P(Hold)=1-|z|, so Buy or
    Sell needs at least three of the four votes net in one direction.
    """

    name = "baseline"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TrendMomentumBaseline":
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        votes = np.sign(X[RULES].fillna(0).to_numpy()).sum(axis=1)
        z = votes / len(RULES)
        return np.column_stack([np.maximum(-z, 0), 1 - np.abs(z), np.maximum(z, 0)])
