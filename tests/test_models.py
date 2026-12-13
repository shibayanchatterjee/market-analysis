import numpy as np
import pandas as pd

from market_analysis.config import Asset
from market_analysis.dataset import build_panel, feature_columns
from market_analysis.labels import BUY
from market_analysis.models.baseline import TrendMomentumBaseline
from market_analysis.models.gbm import GBMModel
from market_analysis.models.registry import Registry
from tests.conftest import synthetic_ohlcv


def panel(n=1500):
    prices = {s: synthetic_ohlcv(n=n, seed=i) for i, s in enumerate(["SPY", "AAA", "BBB", "CCC"])}
    return build_panel(prices, [Asset(s, "sp500") for s in prices], horizon=5)


def test_gbm_fit_predict_calibrated_and_contributions():
    p = panel()
    train = p[p["label"].notna()]
    X, y = train[feature_columns(p)], train["label"].astype(int)
    model = GBMModel(n_estimators=50).fit(X, y)
    proba = model.predict_proba(X.tail(100))
    assert proba.shape == (100, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6)
    contrib = model.contributions(X.tail(10), BUY)
    assert "symbol_id" in contrib.columns and contrib.shape[0] == 10


def test_gbm_handles_unseen_symbol():
    p = panel()
    train = p[p["label"].notna()]
    model = GBMModel(n_estimators=20, calibrate=False).fit(train[feature_columns(p)], train["label"].astype(int))
    other = build_panel({"ZZZ": synthetic_ohlcv(n=400, seed=9)}, [Asset("ZZZ", "sp500")])
    X = other[feature_columns(other)]  # lacks rel_strength (no benchmark)
    assert model.predict_proba(X).shape == (len(X), 3)


def test_registry_roundtrip_and_champion(tmp_path):
    reg = Registry(tmp_path)
    assert reg.champion("sp500", 5) == "baseline"
    reg.save(TrendMomentumBaseline(), "sp500", 5, {"note": "x"})
    reg.set_champion("sp500", 5, "baseline", {"why": "test"})
    loaded = reg.load("sp500", 5)
    assert loaded.name == "baseline"
    assert reg.meta("sp500", 5, "baseline")["note"] == "x"
