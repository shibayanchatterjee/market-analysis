import numpy as np
import pandas as pd
import pytest

from market_analysis.backtest.metrics import performance, strategy_returns, summarize
from market_analysis.backtest.walkforward import run_walk_forward, walk_forward_splits
from market_analysis.config import Asset
from market_analysis.dataset import build_panel
from market_analysis.labels import BUY, HOLD
from market_analysis.models.baseline import TrendMomentumBaseline
from tests.conftest import synthetic_ohlcv


def test_splits_purge_and_cover_without_overlap():
    dates = pd.bdate_range("2020-01-01", periods=1000)
    folds = list(walk_forward_splits(dates, min_train=500, test_size=100, purge=5))
    assert folds[0].test_start == dates[505]
    for f in folds:
        gap = dates.get_loc(f.test_start) - dates.get_loc(f.train_end)
        assert gap == 6  # train_end + 5 purged days + test_start
    for a, b in zip(folds, folds[1:]):
        assert b.test_start > a.test_end
    assert folds[-1].test_end == dates[-1]


def test_walk_forward_baseline_runs_out_of_sample():
    prices = {s: synthetic_ohlcv(n=1200, seed=i) for i, s in enumerate(["SPY", "AAA", "BBB"])}
    assets = [Asset(s, "sp500") for s in prices]
    panel = build_panel(prices, assets, horizon=5)
    preds = run_walk_forward(panel, TrendMomentumBaseline, horizon=5, min_train=400, test_size=100)
    first_test = preds.index.get_level_values("date").min()
    assert first_test > panel.index.get_level_values("date").min()
    np.testing.assert_allclose(preds[["p_sell", "p_hold", "p_buy"]].sum(axis=1), 1.0)
    summary = summarize(preds)
    assert 0 <= summary["classification"]["accuracy"] <= 1
    assert summary["buy_hold"]["max_drawdown"] <= 0


def test_strategy_returns_follow_position_and_costs():
    idx = pd.MultiIndex.from_product([pd.bdate_range("2026-01-01", periods=4), ["X"]], names=["date", "symbol"])
    preds = pd.DataFrame({"signal": [BUY, BUY, HOLD, HOLD], "close": [100.0, 110.0, 121.0, 100.0]}, index=idx)
    daily = strategy_returns(preds, cost_bps=0)
    assert daily["strategy"].tolist() == pytest.approx([0.10, 0.10, 0.0])
    assert daily["buy_hold"].iloc[2] == pytest.approx(100 / 121 - 1)
    with_cost = strategy_returns(preds, cost_bps=10)
    assert with_cost["strategy"].iloc[0] == pytest.approx(0.10 - 0.001)


def test_performance_on_constant_return():
    p = performance(pd.Series([0.001] * 252))
    assert p["cagr"] == pytest.approx(1.001**252 - 1)
    assert p["max_drawdown"] == 0
