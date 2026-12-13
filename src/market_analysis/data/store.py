"""Local Parquet cache per source, incremental updates, and splicing sources together.

Layout: ``data/raw/<source>/<asset_class>/<symbol>.parquet``.

``load`` returns yfinance's adjusted history extended with any newer Alpha Vantage
bars. Those bars are rescaled by the ratio of the two closes on their last common
date, so splits, dividend adjustment and spot-vs-futures level differences don't
leave a jump at the seam.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from market_analysis.config import Asset, Settings
from market_analysis.data.alphavantage import (
    AlphaVantageError,
    AlphaVantageProvider,
    RateLimitError,
    RequestBudget,
)
from market_analysis.data.provider import OHLCV, DataProvider
from market_analysis.data.yahoo import YahooProvider

log = logging.getLogger(__name__)

PRICE_COLS = ["open", "high", "low", "close"]
# Re-download this many recent days on incremental updates to pick up revisions.
REFETCH_DAYS = 7


@dataclass
class UpdateResult:
    symbol: str
    source: str
    new_rows: int
    error: str | None = None


class PriceStore:
    def __init__(self, root: Path, providers: list[DataProvider]):
        self.root = Path(root)
        self.providers = providers

    @classmethod
    def from_settings(cls, settings: Settings) -> "PriceStore":
        providers: list[DataProvider] = []
        if settings.ma_use_yfinance:
            providers.append(YahooProvider())
        if settings.alphavantage_enabled:
            budget = RequestBudget(
                settings.data_dir / "state" / "av_budget.json", settings.ma_daily_request_budget
            )
            providers.append(
                AlphaVantageProvider(
                    settings.alphavantage_api_key,
                    budget,
                    requests_per_minute=settings.ma_requests_per_minute,
                    premium=settings.ma_premium,
                )
            )
        return cls(settings.data_dir / "raw", providers)

    def path(self, source: str, asset: Asset) -> Path:
        safe = asset.symbol.replace("/", "_").replace("=", "_")
        return self.root / source / asset.asset_class / f"{safe}.parquet"

    def read(self, source: str, asset: Asset) -> pd.DataFrame:
        p = self.path(source, asset)
        if not p.exists():
            return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], name="date"))
        return pd.read_parquet(p)

    def last_updated(self, source: str, asset: Asset) -> float:
        p = self.path(source, asset)
        return p.stat().st_mtime if p.exists() else 0.0

    def update(self, asset: Asset, provider: DataProvider) -> UpdateResult:
        cached = self.read(provider.name, asset)
        start = None
        if not cached.empty:
            start = (cached.index.max() - timedelta(days=REFETCH_DAYS)).date()
        try:
            fresh = provider.daily(asset, start=start)
        except RateLimitError:
            raise
        except (AlphaVantageError, OSError, ValueError, KeyError) as exc:
            log.warning("%s %s: %s", provider.name, asset.symbol, exc)
            return UpdateResult(asset.symbol, provider.name, 0, str(exc))
        merged = merge(cached, fresh)
        new_rows = len(merged) - len(cached)
        p = self.path(provider.name, asset)
        p.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(p)
        return UpdateResult(asset.symbol, provider.name, new_rows)

    def load(self, asset: Asset) -> pd.DataFrame:
        """Best available daily series for an asset across sources."""
        yf = self.read("yfinance", asset)
        av = self.read("alphavantage", asset)
        return splice(yf, av)


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Union of two frames; on overlapping dates the newer download wins."""
    if old.empty:
        return new.sort_index()
    if new.empty:
        return old.sort_index()
    both = pd.concat([old, new])
    return both[~both.index.duplicated(keep="last")].sort_index()


def splice(base: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    """Extend ``base`` with rows of ``ext`` dated after base's end, level-matched."""
    if base.empty:
        return ext.copy()
    if ext.empty:
        return base.copy()
    tail = ext[ext.index > base.index.max()]
    if tail.empty:
        return base.copy()
    common = base.index.intersection(ext.index)
    tail = tail.copy()
    if len(common):
        anchor = common.max()
        ratio = base.at[anchor, "close"] / ext.at[anchor, "close"]
        tail[PRICE_COLS] = tail[PRICE_COLS] * ratio
    else:
        log.warning("no overlapping dates between sources; appending without level match")
    return pd.concat([base, tail]).sort_index()
