import numpy as np
import pandas as pd
import pytest

from market_analysis.config import Asset
from market_analysis.dataset import build_panel, feature_columns
from market_analysis.features.technical import technical_features
from market_analysis.labels import BUY, HOLD, SELL, make_labels
from tests.conftest import synthetic_ohlcv


def test_features_have_no_lookahead(ohlcv):
    full = technical_features(ohlcv)
    for cut in (250, 400, 599):
        partial = technical_features(ohlcv.iloc[: cut + 1])
        pd.testing.assert_frame_equal(full.iloc[: cut + 1], partial, check_exact=False, rtol=1e-9)


def test_features_change_if_past_changes_not_if_future_changes(ohlcv):
    base = technical_features(ohlcv)
    future_shock = ohlcv.copy()
    future_shock.iloc[450:, future_shock.columns.get_loc("close")] *= 3
    shocked = technical_features(future_shock)
    pd.testing.assert_frame_equal(base.iloc[:450], shocked.iloc[:450])


def test_rsi_bounds(ohlcv):
    rsi = technical_features(ohlcv)["rsi_14"].dropna()
    assert rsi.between(0, 100).all()


def test_labels_on_known_series():
    # flat for 30 days with tiny noise, then a jump up, then a drop
    noise = np.tile([1.0, 1.001], 15)
    close = pd.Series(np.r_[noise * 100, [110] * 5, [90] * 5], index=pd.bdate_range("2026-01-01", periods=40))
    lab = make_labels(close, horizon=1, k=0.5)
    assert lab.iloc[29] == BUY  # 100.1 -> 110
    assert lab.iloc[34] == SELL  # 110 -> 90
    assert lab.iloc[36] == HOLD  # 90 -> 90 after a volatile stretch: no move
    assert np.isnan(lab.iloc[-1])  # future unknown


def test_label_balance_reasonable(ohlcv):
    lab = make_labels(ohlcv["close"], horizon=5, k=0.5).dropna()
    shares = lab.value_counts(normalize=True)
    assert all(0.2 < shares[c] < 0.5 for c in (SELL, HOLD, BUY))


def test_panel_pools_symbols_with_cross_asset_features():
    prices = {"SPY": synthetic_ohlcv(seed=1), "AAPL": synthetic_ohlcv(seed=2)}
    assets = [Asset("SPY", "sp500"), Asset("AAPL", "sp500")]
    panel = build_panel(prices, assets, horizon=5)
    assert set(panel.index.get_level_values("symbol")) == {"SPY", "AAPL"}
    assert "rel_strength_20" in feature_columns(panel)
    assert panel.loc[(slice(None), "AAPL"), "rel_strength_20"].notna().any()
    # most recent rows kept with unknown labels for recommending
    last = panel.xs("AAPL", level="symbol").tail(5)
    assert last["label"].isna().all()
