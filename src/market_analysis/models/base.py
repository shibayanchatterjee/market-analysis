"""Model contract: probabilities for (Sell, Hold, Buy) per row."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class SignalModel(Protocol):
    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SignalModel": ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Array of shape (n, 3): columns are P(Sell), P(Hold), P(Buy)."""
        ...
