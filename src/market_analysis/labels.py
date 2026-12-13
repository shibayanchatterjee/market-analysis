"""Buy/Hold/Sell targets from forward returns, scaled by each symbol's volatility."""

from __future__ import annotations

import numpy as np
import pandas as pd

SELL, HOLD, BUY = 0, 1, 2
CLASS_NAMES = {SELL: "Sell", HOLD: "Hold", BUY: "Buy"}


def forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """Log return from close[t] to close[t + horizon]; NaN for the last ``horizon`` rows."""
    return np.log(close.shift(-horizon) / close)


def make_labels(close: pd.Series, horizon: int = 5, k: float = 0.5, vol_window: int = 20) -> pd.Series:
    """Buy if the forward return beats +k·σ_h, Sell if below −k·σ_h, else Hold.

    σ_h is trailing daily volatility (known at t) scaled to the horizon, so a
    calm stock and a volatile coin are judged by comparable bars.
    """
    fwd = forward_return(close, horizon)
    sigma = np.log(close).diff().rolling(vol_window).std() * np.sqrt(horizon)
    labels = pd.Series(HOLD, index=close.index, dtype="float64")
    labels[fwd > k * sigma] = BUY
    labels[fwd < -k * sigma] = SELL
    labels[fwd.isna() | sigma.isna()] = np.nan
    return labels
