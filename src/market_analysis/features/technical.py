"""Per-symbol technical features.

Every feature at date t uses only bars up to and including t (backward-looking
rolling windows), so features never see the future. tests/test_features.py checks this.
Features are scale-free (returns, ratios, z-scores) so one model can be pooled
across symbols with very different price levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).where(loss > 0, 100.0).where(gain.notna())


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def technical_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    logret = np.log(close).diff()
    f = pd.DataFrame(index=df.index)

    for n in (1, 5, 10, 20, 60):
        f[f"ret_{n}"] = np.log(close / close.shift(n))
    for n in (10, 20, 60):
        f[f"vol_{n}"] = logret.rolling(n).std()
    f["vol_ratio"] = f["vol_10"] / f["vol_60"]

    sma = {n: close.rolling(n).mean() for n in (20, 50, 200)}
    for n, s in sma.items():
        f[f"dist_sma_{n}"] = close / s - 1
    f["sma_50_200"] = sma[50] / sma[200] - 1

    f["rsi_14"] = _rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / close

    std20 = close.rolling(20).std()
    f["bb_pos"] = (close - sma[20]) / (2 * std20)
    f["atr_pct"] = _atr(df, 14) / close
    f["hl_range"] = (df["high"] - df["low"]) / close
    f["drawdown_252"] = close / close.rolling(252, min_periods=20).max() - 1

    logvol = np.log(df["volume"].where(df["volume"] > 0))
    f["volume_z_20"] = (logvol - logvol.rolling(20).mean()) / logvol.rolling(20).std()

    return f.replace([np.inf, -np.inf], np.nan)


# Features that must be present for a row to be usable (volume may be missing for
# metals / close-only series; LightGBM handles those NaNs natively).
REQUIRED = ["ret_60", "vol_60", "dist_sma_200", "sma_50_200", "rsi_14", "macd_hist"]
