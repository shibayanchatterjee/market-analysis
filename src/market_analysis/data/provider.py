"""Common contract for price sources."""

from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd

from market_analysis.config import Asset

OHLCV = ["open", "high", "low", "close", "volume"]


class DataProvider(Protocol):
    name: str

    def supports(self, asset: Asset) -> bool: ...

    def daily(self, asset: Asset, start: date | None = None) -> pd.DataFrame:
        """Daily bars indexed by a tz-naive DatetimeIndex named ``date``, columns OHLCV."""
        ...


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce to the canonical OHLCV frame: sorted, de-duplicated, float columns."""
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "date"
    for col in OHLCV:
        if col not in out.columns:
            out[col] = out["close"] if col in ("open", "high", "low") else float("nan")
    out = out[OHLCV].apply(pd.to_numeric, errors="coerce").astype("float64")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["close"])
