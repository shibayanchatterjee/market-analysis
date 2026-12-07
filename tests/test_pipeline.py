import pandas as pd

from market_analysis.config import Asset, Settings, Universe
from market_analysis.pipeline import Context, choose_champion
from tests.conftest import synthetic_ohlcv


class StubProvider:
    name = "yfinance"

    def __init__(self, n=1300):
        self.n = n

    def supports(self, asset):
        return True

    def daily(self, asset, start=None):
        return synthetic_ohlcv(n=self.n, seed=hash(asset.symbol) % 1000)


def make_ctx(tmp_path):
    settings = Settings(ma_home=tmp_path, alphavantage_api_key="", ma_use_yfinance=False, _env_file=None)
    universe = Universe([Asset("SPY", "indices"), Asset("QQQ", "indices"), Asset("DIA", "indices")])
    ctx = Context(settings=settings, universe=universe)
    ctx.store.providers = [StubProvider()]
    return ctx


def test_end_to_end_fetch_backtest_train_recommend(tmp_path):
    ctx = make_ctx(tmp_path)
    results, note = ctx.fetch(ctx.universe.assets)
    assert note is None and all(r.new_rows > 0 for r in results)

    report = ctx.backtest("indices", horizon=5, min_train=400, test_size=200)
    assert report["champion"] in ("baseline", "gbm")
    assert (tmp_path / "reports" / "backtest_indices_h5.html").exists()

    saved = ctx.train("indices", horizon=5)
    assert set(saved) == {"baseline", "gbm"}

    recs = ctx.recommend("indices", horizon=5)
    assert set(recs["symbol"]) == {"SPY", "QQQ", "DIA"}
    assert recs["signal"].isin(["Buy", "Hold", "Sell"]).all()
    assert recs["drivers"].str.len().gt(0).all()
    assert (tmp_path / "data" / "recommendations" / "latest_h5.parquet").exists()


def test_recommend_works_untrained_with_baseline(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.fetch(ctx.universe.assets)
    recs = ctx.recommend("indices")
    assert (recs["model"] == "baseline").all()


def test_champion_requires_beating_baseline():
    s = lambda sharpe: {"strategy": {"sharpe": sharpe}}
    assert choose_champion({"baseline": s(0.8), "gbm": s(0.9)}) == "gbm"
    assert choose_champion({"baseline": s(0.8), "gbm": s(0.5)}) == "baseline"
