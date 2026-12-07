"""Features relating a symbol to its asset class's benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

BENCHMARK = {
    "indices": "SPY",
    "nasdaq": "QQQ",
    "sp500": "SPY",
    "dow": "DIA",
    "crypto": "BTC",
    "metals": "GOLD",
}


def relative_strength(close: pd.Series, bench_close: pd.Series) -> pd.DataFrame:
    bench = bench_close.reindex(close.index).ffill()
    f = pd.DataFrame(index=close.index)
    for n in (20, 60):
        f[f"rel_strength_{n}"] = np.log(close / close.shift(n)) - np.log(bench / bench.shift(n))
    return f


def gold_silver_ratio_z(gold: pd.Series, silver: pd.Series, index: pd.Index) -> pd.Series:
    """Z-score of the gold/silver ratio over the past year; a classic metals regime signal."""
    ratio = (gold / silver).dropna()
    z = (ratio - ratio.rolling(252, min_periods=60).mean()) / ratio.rolling(252, min_periods=60).std()
    return z.reindex(index).ffill().rename("gold_silver_z")
