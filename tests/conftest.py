import numpy as np
import pandas as pd
import pytest


def synthetic_ohlcv(n=600, seed=0, drift=0.0003, vol=0.01, start=100.0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2022-01-03", periods=n, name="date")
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    open_ = np.r_[start, close[:-1]]
    volume = rng.lognormal(15, 0.3, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


@pytest.fixture
def ohlcv():
    return synthetic_ohlcv()
