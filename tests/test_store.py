import numpy as np
import pandas as pd
import pytest

from market_analysis.config import Asset
from market_analysis.data.provider import normalize
from market_analysis.data.store import PriceStore, merge, splice


def frame(dates, closes):
    idx = pd.to_datetime(dates)
    c = np.asarray(closes, dtype=float)
    return normalize(pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx))


def test_merge_newer_wins_and_dedupes():
    old = frame(["2026-01-01", "2026-01-02"], [1, 2])
    new = frame(["2026-01-02", "2026-01-03"], [20, 3])
    m = merge(old, new)
    assert list(m["close"]) == [1, 20, 3]


def test_splice_rescales_extension_at_overlap():
    # base is adjusted (half the level of ext, as after a 2:1 split adjustment)
    base = frame(["2026-01-01", "2026-01-02", "2026-01-05"], [50, 51, 52])
    ext = frame(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], [102, 104, 106, 110])
    s = splice(base, ext)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]
    assert s.loc["2026-01-06", "close"] == pytest.approx(53)
    assert s.loc["2026-01-07", "close"] == pytest.approx(55)


def test_splice_handles_missing_sources():
    a = frame(["2026-01-01"], [1])
    empty = a.iloc[0:0]
    assert splice(empty, a).equals(a)
    assert splice(a, empty).equals(a)


class StubProvider:
    def __init__(self, name, frames):
        self.name = name
        self.frames = list(frames)
        self.starts = []

    def supports(self, asset):
        return True

    def daily(self, asset, start=None):
        self.starts.append(start)
        return self.frames.pop(0)


def test_store_update_is_incremental(tmp_path):
    asset = Asset("SPY", "indices")
    first = frame(pd.bdate_range("2026-01-01", periods=30), np.arange(30) + 100)
    second = frame(pd.bdate_range("2026-02-05", periods=5), [200, 201, 202, 203, 204])
    provider = StubProvider("yfinance", [first, second])
    store = PriceStore(tmp_path, [provider])

    r1 = store.update(asset, provider)
    r2 = store.update(asset, provider)

    assert r1.new_rows == 30
    assert provider.starts[0] is None
    assert provider.starts[1] is not None  # second call asks only for recent dates
    assert store.load(asset).index.max() == second.index.max()
    assert r2.new_rows == len(store.load(asset)) - 30
