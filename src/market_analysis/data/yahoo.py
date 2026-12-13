"""yfinance source: full adjusted history, and platinum, which Alpha Vantage lacks."""

from __future__ import annotations

from datetime import date

import pandas as pd

from market_analysis.config import Asset
from market_analysis.data.provider import OHLCV, normalize


class YahooProvider:
    name = "yfinance"

    def supports(self, asset: Asset) -> bool:
        return bool(asset.yf)

    def daily(self, asset: Asset, start: date | None = None) -> pd.DataFrame:
        import yfinance as yf

        ticker = yf.Ticker(asset.yf)
        if start is None:
            raw = ticker.history(period="max", auto_adjust=True)
        else:
            raw = ticker.history(start=start.isoformat(), auto_adjust=True)
        if raw.empty:
            return normalize(pd.DataFrame(columns=OHLCV))
        raw = raw.rename(columns=str.lower)
        return normalize(raw)
