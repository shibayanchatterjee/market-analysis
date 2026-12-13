"""Classification and trading metrics for out-of-sample predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, precision_recall_fscore_support

from market_analysis.labels import BUY, CLASS_NAMES, HOLD, SELL


def classification_metrics(preds: pd.DataFrame) -> dict:
    known = preds[preds["label"].notna()]
    y = known["label"].astype(int).to_numpy()
    yhat = known["signal"].to_numpy()
    proba = np.clip(known[["p_sell", "p_hold", "p_buy"]].to_numpy(), 1e-6, 1)
    proba = proba / proba.sum(axis=1, keepdims=True)
    precision, recall, _, support = precision_recall_fscore_support(
        y, yhat, labels=[SELL, HOLD, BUY], zero_division=0
    )
    return {
        "rows": int(len(known)),
        "accuracy": float(accuracy_score(y, yhat)),
        "log_loss": float(log_loss(y, proba, labels=[SELL, HOLD, BUY])),
        **{f"precision_{CLASS_NAMES[c].lower()}": float(precision[i]) for i, c in enumerate([SELL, HOLD, BUY])},
        **{f"recall_{CLASS_NAMES[c].lower()}": float(recall[i]) for i, c in enumerate([SELL, HOLD, BUY])},
        "signal_share_buy": float((yhat == BUY).mean()),
        "signal_share_sell": float((yhat == SELL).mean()),
    }


def strategy_returns(preds: pd.DataFrame, allow_short: bool = False, cost_bps: float = 5.0) -> pd.DataFrame:
    """Daily equal-weight portfolio returns: strategy vs buy-and-hold.

    Position decided at the close of day t from that day's signal, earning the
    return from t to t+1. Costs are charged on each change of position.
    """
    df = preds[["signal", "close"]].copy()
    g = df.groupby(level="symbol")
    df["next_ret"] = g["close"].shift(-1) / df["close"] - 1
    pos = (df["signal"] == BUY).astype(float)
    if allow_short:
        pos -= (df["signal"] == SELL).astype(float)
    df["pos"] = pos
    turnover = df.groupby(level="symbol")["pos"].diff().abs().fillna(df["pos"].abs())
    df["strat"] = df["pos"] * df["next_ret"] - turnover * cost_bps / 1e4
    df = df.dropna(subset=["next_ret"])
    daily = df.groupby(level="date").agg(
        strategy=("strat", "mean"), buy_hold=("next_ret", "mean"), exposure=("pos", lambda p: p.abs().mean())
    )
    daily["turnover"] = turnover.reindex(df.index).groupby(level="date").mean()
    return daily


def performance(returns: pd.Series, periods_per_year: int = 252) -> dict:
    r = returns.dropna()
    if r.empty:
        return {"cagr": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "total_return": np.nan}
    equity = (1 + r).cumprod()
    years = len(r) / periods_per_year
    vol = r.std() * np.sqrt(periods_per_year)
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan,
        "ann_vol": float(vol),
        "sharpe": float(r.mean() / r.std() * np.sqrt(periods_per_year)) if r.std() > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


def summarize(preds: pd.DataFrame, periods_per_year: int = 252, allow_short: bool = False, cost_bps: float = 5.0) -> dict:
    daily = strategy_returns(preds, allow_short=allow_short, cost_bps=cost_bps)
    return {
        "classification": classification_metrics(preds),
        "strategy": performance(daily["strategy"], periods_per_year),
        "buy_hold": performance(daily["buy_hold"], periods_per_year),
        "exposure": float(daily["exposure"].mean()),
        "daily_turnover": float(daily["turnover"].mean()),
        "start": str(daily.index.min().date()),
        "end": str(daily.index.max().date()),
    }
