"""Assemble a pooled (date, symbol) panel of features and labels for an asset class."""

from __future__ import annotations

import pandas as pd

from market_analysis.config import Asset
from market_analysis.features.cross_asset import BENCHMARK, gold_silver_ratio_z, relative_strength
from market_analysis.features.technical import REQUIRED, technical_features
from market_analysis.labels import forward_return, make_labels

MIN_ROWS = 260  # about a year: enough for the 200-day SMA plus some samples


def build_panel(
    prices: dict[str, pd.DataFrame],
    assets: list[Asset],
    horizon: int = 5,
    k: float = 0.5,
    benchmarks: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Rows indexed by (date, symbol): features, ``label``, ``fwd_return``, ``close``.

    Rows whose label is unknown yet (the last ``horizon`` days) are kept with NaN
    label: they are the rows we recommend from.
    """
    benchmarks = {**prices, **(benchmarks or {})}
    frames = []
    for asset in assets:
        df = prices.get(asset.symbol)
        if df is None or len(df) < MIN_ROWS:
            continue
        f = technical_features(df)
        bench_sym = BENCHMARK.get(asset.asset_class)
        if bench_sym and bench_sym in benchmarks and bench_sym != asset.symbol:
            f = f.join(relative_strength(df["close"], benchmarks[bench_sym]["close"]))
        if asset.asset_class == "metals" and {"GOLD", "SILVER"} <= benchmarks.keys():
            f["gold_silver_z"] = gold_silver_ratio_z(
                benchmarks["GOLD"]["close"], benchmarks["SILVER"]["close"], df.index
            )
        f["label"] = make_labels(df["close"], horizon, k)
        f["fwd_return"] = forward_return(df["close"], horizon)
        f["close"] = df["close"]
        f["symbol"] = asset.symbol
        frames.append(f.dropna(subset=REQUIRED))
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames)
    panel.index.name = "date"
    return panel.set_index("symbol", append=True).sort_index()


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in ("label", "fwd_return", "close")]
