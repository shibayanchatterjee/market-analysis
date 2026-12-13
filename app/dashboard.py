"""Streamlit dashboard: ranked recommendations, per-symbol detail, backtest curves.

Run with `ma dashboard` (or `streamlit run app/dashboard.py`).
"""

from __future__ import annotations

import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_analysis.backtest.metrics import strategy_returns
from market_analysis.pipeline import Context

st.set_page_config(page_title="Market recommendations", layout="wide")

# Validated categorical slots (light, dark) and reserved status colors.
LIGHT = {"s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "muted": "#666666", "grid": "#e6e6e6"}
DARK = {"s1": "#338ced", "s2": "#e76624", "s3": "#00a888", "muted": "#9c9c9c", "grid": "#333333"}
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
SIGNAL_ICON = {"Buy": "▲ Buy", "Sell": "▼ Sell", "Hold": "● Hold"}


def palette() -> dict:
    theme = getattr(getattr(st, "context", None), "theme", None)
    return DARK if getattr(theme, "type", "light") == "dark" else LIGHT


@st.cache_resource
def context() -> Context:
    return Context()


@st.cache_data(ttl=600)
def recommendations(horizon: int, _stamp: float) -> pd.DataFrame:
    ctx = context()
    path = ctx.settings.data_dir / "recommendations" / f"latest_h{horizon}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return ctx.recommend(horizon=horizon)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    p = palette()
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor=p["grid"], showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor=p["muted"], spikedash="dot")
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False)
    return fig


ctx = context()

# -- sidebar --------------------------------------------------------------
st.sidebar.header("Filters")
rec_dir = ctx.settings.data_dir / "recommendations"
horizons = sorted({int(m.group(1)) for f in rec_dir.glob("latest_h*.parquet") if (m := re.search(r"h(\d+)", f.stem))}) or [5]
horizon = st.sidebar.selectbox("Horizon (trading days)", horizons, index=horizons.index(5) if 5 in horizons else 0)
signals = st.sidebar.multiselect("Signals", ["Buy", "Hold", "Sell"], default=["Buy", "Hold", "Sell"])
min_conf = st.sidebar.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
if st.sidebar.button("Recompute from cached prices"):
    ctx.recommend(horizon=horizon)
    st.cache_data.clear()
st.sidebar.caption("Fetch new prices with `ma fetch`; retrain with `ma backtest` then `ma train`.")

latest_file = rec_dir / f"latest_h{horizon}.parquet"
recs = recommendations(horizon, latest_file.stat().st_mtime if latest_file.exists() else 0.0)

st.title("Market recommendations")
st.warning("Research and education only. Not financial advice. Past backtest results do not predict future returns.",
           icon="⚠️")

if recs.empty:
    st.error("No recommendations yet. Run `ma fetch` (and optionally `ma backtest` and `ma train`) first.")
    st.stop()

view = recs[recs["signal"].isin(signals) & (recs["confidence"] >= min_conf)]

as_of = pd.to_datetime(recs["as_of"]).max().date()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Data as of", str(as_of))
c2.metric("▲ Buy", int((view["signal"] == "Buy").sum()))
c3.metric("● Hold", int((view["signal"] == "Hold").sum()))
c4.metric("▼ Sell", int((view["signal"] == "Sell").sum()))

# -- ranked tables per asset class ----------------------------------------
classes = [c for c in ctx.universe.asset_classes if c in set(recs["asset_class"])]
tabs = st.tabs(classes)
for tab, cls in zip(tabs, classes):
    with tab:
        info = ctx.registry.champion_info(cls, horizon)
        report_path = ctx.settings.reports_dir / f"backtest_{cls}_h{horizon}.json"
        if report_path.exists():
            report = json.loads(report_path.read_text("utf-8"))
            champ = report["models"][report["champion"]]
            st.caption(
                f"Model: **{report['champion']}** · out-of-sample {champ['start']} → {champ['end']}: "
                f"Sharpe {champ['strategy']['sharpe']:.2f} vs buy & hold {champ['buy_hold']['sharpe']:.2f}, "
                f"max drawdown {champ['strategy']['max_drawdown']:.0%} vs {champ['buy_hold']['max_drawdown']:.0%}"
            )
        else:
            st.caption(f"Model: **{info['model']}** · not backtested yet (run `ma backtest -c {cls}`)")
        rows = view[view["asset_class"] == cls].copy()
        if rows.empty:
            st.info("Nothing matches the filters.")
            continue
        rows["signal"] = rows["signal"].map(SIGNAL_ICON)
        st.dataframe(
            rows[["symbol", "name", "as_of", "close", "signal", "confidence", "p_buy", "p_sell", "drivers"]],
            hide_index=True,
            width="stretch",
            column_config={
                "as_of": st.column_config.DateColumn("as of"),
                "close": st.column_config.NumberColumn(format="%.2f"),
                "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                "p_buy": st.column_config.NumberColumn("P(buy)", format="percent"),
                "p_sell": st.column_config.NumberColumn("P(sell)", format="percent"),
                "drivers": st.column_config.TextColumn("top drivers", width="large"),
            },
        )

# -- detail ----------------------------------------------------------------
st.header("Symbol detail")
col_a, col_b = st.columns([1, 3])
symbol = col_a.selectbox("Symbol", recs["symbol"].tolist())
years = col_a.select_slider("Window", options=[1, 2, 5, 10, 20], value=2, format_func=lambda y: f"{y}y")
asset = ctx.universe.get(symbol)
row = recs[recs["symbol"] == symbol].iloc[0]
col_a.metric("Signal", SIGNAL_ICON[row["signal"]], f"confidence {row['confidence']:.0%}", delta_color="off")
col_a.caption(f"Drivers: {row['drivers']}")

prices = ctx.store.load(asset)
p = palette()
if not prices.empty:
    start = prices.index.max() - pd.DateOffset(years=years)
    px_ = prices[prices.index >= start]
    full_close = prices["close"]
    fig = go.Figure()
    fig.add_scatter(x=px_.index, y=px_["close"], name="close", line=dict(color=p["s1"], width=2))
    for n, key in ((50, "s2"), (200, "s3")):
        sma = full_close.rolling(n).mean().loc[px_.index]
        fig.add_scatter(x=px_.index, y=sma, name=f"{n}-day avg", line=dict(color=p[key], width=2))

    preds_path = ctx.settings.reports_dir / f"backtest_{asset.asset_class}_h{horizon}_{row['model']}.parquet"
    if preds_path.exists():
        preds = pd.read_parquet(preds_path)
        if symbol in preds.index.get_level_values("symbol"):
            hist = preds.xs(symbol, level="symbol")
            hist = hist[hist.index >= start]
            # mark only where the signal changes, to keep the chart readable
            changes = hist[hist["signal"].ne(hist["signal"].shift())]
            for sig, color, marker, label in ((2, GOOD, "triangle-up", "Buy signal"),
                                              (0, CRITICAL, "triangle-down", "Sell signal")):
                pts = changes[changes["signal"] == sig]
                fig.add_scatter(x=pts.index, y=pts["close"], mode="markers", name=label,
                                marker=dict(symbol=marker, size=10, color=color,
                                            line=dict(width=2, color="rgba(255,255,255,0.9)")))
    fig.update_layout(title=f"{asset.name} · daily close")
    col_b.plotly_chart(style_fig(fig, 420), width="stretch", theme="streamlit")

# -- backtest equity curves --------------------------------------------------
st.header("Backtest: out-of-sample growth of $1")
bt_cls = st.selectbox("Asset class", classes, index=classes.index(asset.asset_class) if asset.asset_class in classes else 0)
curves = {}
for name in ("gbm", "baseline"):
    path = ctx.settings.reports_dir / f"backtest_{bt_cls}_h{horizon}_{name}.parquet"
    if path.exists():
        curves[name] = strategy_returns(pd.read_parquet(path))
if not curves:
    st.info(f"No backtest yet for {bt_cls}. Run `ma backtest -c {bt_cls}`.")
else:
    fig = go.Figure()
    first = next(iter(curves.values()))
    fig.add_scatter(x=first.index, y=(1 + first["buy_hold"]).cumprod(), name="buy & hold",
                    line=dict(color=p["s1"], width=2))
    for name, key in (("gbm", "s2"), ("baseline", "s3")):
        if name in curves:
            fig.add_scatter(x=curves[name].index, y=(1 + curves[name]["strategy"]).cumprod(), name=name,
                            line=dict(color=p[key], width=2))
    fig.update_yaxes(type="log", title="growth of $1 (log)")
    st.plotly_chart(style_fig(fig, 420), width="stretch", theme="streamlit")
    with st.expander("Table view"):
        table = pd.DataFrame({"buy & hold": (1 + first["buy_hold"]).cumprod()})
        for name, daily in curves.items():
            table[name] = (1 + daily["strategy"]).cumprod()
        st.dataframe(table.resample("YE").last().round(3), width="stretch")
