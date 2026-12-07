"""End-to-end operations shared by the CLI and the dashboard."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from market_analysis.backtest.metrics import strategy_returns, summarize
from market_analysis.backtest.walkforward import run_walk_forward
from market_analysis.config import Asset, Settings, Universe, get_settings, load_universe
from market_analysis.data.alphavantage import RateLimitError
from market_analysis.data.store import PriceStore, UpdateResult
from market_analysis.dataset import build_panel, feature_columns
from market_analysis.features.cross_asset import BENCHMARK
from market_analysis.labels import BUY, CLASS_NAMES, SELL
from market_analysis.models.baseline import RULES
from market_analysis.models.registry import MODELS, Registry

log = logging.getLogger(__name__)

DEFAULT_HORIZON = 5
DEFAULT_K = 0.5


def periods_per_year(asset_class: str) -> int:
    return 365 if asset_class == "crypto" else 252


@dataclass
class Context:
    settings: Settings = field(default_factory=get_settings)
    universe: Universe = field(default_factory=load_universe)

    def __post_init__(self):
        self.store = PriceStore.from_settings(self.settings)
        self.registry = Registry(self.settings.models_dir)

    # -- data --------------------------------------------------------------

    def fetch(self, assets: list[Asset], force: bool = False) -> tuple[list[UpdateResult], str | None]:
        """Update every source for ``assets``. Alpha Vantage calls go stalest-first and
        stop when the daily budget runs out; the returned note says so."""
        results: list[UpdateResult] = []
        note = None
        today = pd.Timestamp.today().normalize().timestamp()
        for provider in self.store.providers:
            todo = [a for a in assets if provider.supports(a)]
            if provider.name == "alphavantage":
                todo.sort(key=lambda a: self.store.last_updated(provider.name, a))
                if not force:
                    todo = [a for a in todo if self.store.last_updated(provider.name, a) < today]
            for asset in todo:
                try:
                    results.append(self.store.update(asset, provider))
                except RateLimitError as exc:
                    skipped = len(todo) - todo.index(asset)
                    note = f"Alpha Vantage budget reached; {skipped} symbol(s) left for tomorrow ({exc})"
                    break
        return results, note

    def prices(self, assets: list[Asset]) -> dict[str, pd.DataFrame]:
        out = {}
        for a in assets:
            df = self.store.load(a)
            if not df.empty:
                out[a.symbol] = df
        return out

    def panel(self, asset_class: str, horizon: int = DEFAULT_HORIZON, k: float = DEFAULT_K) -> pd.DataFrame:
        assets = self.universe.by_class(asset_class)
        bench_syms = {BENCHMARK.get(asset_class)} | ({"GOLD", "SILVER"} if asset_class == "metals" else set())
        bench_assets = [self.universe.get(s) for s in bench_syms if s]
        prices = self.prices(assets)
        benchmarks = self.prices([a for a in bench_assets if a.symbol not in prices])
        panel = build_panel(prices, assets, horizon, k, benchmarks)
        if panel.empty:
            raise ValueError(f"no usable price history for {asset_class}; run `ma fetch -c {asset_class}` first")
        return panel

    # -- models ------------------------------------------------------------

    def backtest(
        self,
        asset_class: str,
        horizon: int = DEFAULT_HORIZON,
        models: list[str] | None = None,
        min_train: int = 756,
        test_size: int = 252,
        cost_bps: float = 5.0,
        allow_short: bool = False,
    ) -> dict:
        models = models or list(MODELS)
        panel = self.panel(asset_class, horizon)
        ppy = periods_per_year(asset_class)
        out_dir = self.settings.reports_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries = {}
        curves = {}
        for name in models:
            preds = run_walk_forward(panel, MODELS[name], horizon, min_train, test_size)
            summaries[name] = summarize(preds, ppy, allow_short, cost_bps)
            preds.to_parquet(out_dir / f"backtest_{asset_class}_h{horizon}_{name}.parquet")
            curves[name] = strategy_returns(preds, allow_short, cost_bps)

        champion = choose_champion(summaries)
        self.registry.set_champion(
            asset_class, horizon, champion,
            {"sharpe": {m: s["strategy"]["sharpe"] for m, s in summaries.items()},
             "decided": date.today().isoformat()},
        )
        report = {"asset_class": asset_class, "horizon": horizon, "champion": champion, "models": summaries}
        (out_dir / f"backtest_{asset_class}_h{horizon}.json").write_text(json.dumps(report, indent=2), "utf-8")
        write_html_report(out_dir / f"backtest_{asset_class}_h{horizon}.html", report, curves)
        return report

    def train(self, asset_class: str, horizon: int = DEFAULT_HORIZON, models: list[str] | None = None) -> dict:
        panel = self.panel(asset_class, horizon)
        train = panel[panel["label"].notna()]
        features = feature_columns(panel)
        dates = train.index.get_level_values("date")
        backtest_path = self.settings.reports_dir / f"backtest_{asset_class}_h{horizon}.json"
        backtest = json.loads(backtest_path.read_text("utf-8")) if backtest_path.exists() else None
        saved = {}
        for name in models or list(MODELS):
            model = MODELS[name]().fit(train[features], train["label"].astype(int))
            meta = {
                "features": features,
                "train_start": str(dates.min().date()),
                "train_end": str(dates.max().date()),
                "rows": int(len(train)),
                "symbols": sorted(train.index.get_level_values("symbol").unique()),
                "backtest": (backtest or {}).get("models", {}).get(name),
            }
            saved[name] = str(self.registry.save(model, asset_class, horizon, meta))
        return saved

    def recommend(self, asset_class: str | None = None, horizon: int = DEFAULT_HORIZON, save: bool = True) -> pd.DataFrame:
        classes = [asset_class] if asset_class else self.universe.asset_classes
        frames = []
        for cls in classes:
            try:
                frames.append(self._recommend_class(cls, horizon))
            except (ValueError, FileNotFoundError) as exc:
                log.warning("%s: %s", cls, exc)
        if not frames:
            return pd.DataFrame()
        recs = pd.concat(frames, ignore_index=True)
        recs = recs.sort_values(["asset_class", "score"], ascending=[True, False]).reset_index(drop=True)
        if save:
            d = self.settings.data_dir / "recommendations"
            d.mkdir(parents=True, exist_ok=True)
            recs.to_parquet(d / f"{date.today().isoformat()}_h{horizon}.parquet")
            recs.to_parquet(d / f"latest_h{horizon}.parquet")
        return recs

    def _recommend_class(self, asset_class: str, horizon: int) -> pd.DataFrame:
        panel = self.panel(asset_class, horizon)
        latest = panel.groupby(level="symbol").tail(1)
        name = self.registry.champion(asset_class, horizon)
        try:
            model = self.registry.load(asset_class, horizon, name)
        except FileNotFoundError:
            if name != "baseline":
                raise
            model = MODELS["baseline"]()  # rule-based: usable untrained
        X = latest[feature_columns(panel)]
        proba = model.predict_proba(X)
        signal = proba.argmax(axis=1)
        drivers = explain(model, X, signal)
        names = {a.symbol: a.name for a in self.universe.by_class(asset_class)}
        idx = latest.index
        return pd.DataFrame({
            "asset_class": asset_class,
            "symbol": idx.get_level_values("symbol"),
            "name": [names.get(s, s) for s in idx.get_level_values("symbol")],
            "as_of": idx.get_level_values("date").date,
            "close": latest["close"].to_numpy(),
            "signal": [CLASS_NAMES[s] for s in signal],
            "confidence": proba.max(axis=1),
            "p_buy": proba[:, BUY],
            "p_hold": proba[:, 1],
            "p_sell": proba[:, SELL],
            "score": proba[:, BUY] - proba[:, SELL],
            "model": model.name,
            "horizon": horizon,
            "drivers": drivers,
        })


def choose_champion(summaries: dict) -> str:
    """The learned model must beat the baseline's out-of-sample Sharpe to be used."""
    if "gbm" not in summaries or "baseline" not in summaries:
        return next(iter(summaries))
    gbm = summaries["gbm"]["strategy"]["sharpe"]
    base = summaries["baseline"]["strategy"]["sharpe"]
    if np.isfinite(gbm) and (not np.isfinite(base) or gbm > base):
        return "gbm"
    return "baseline"


def explain(model, X: pd.DataFrame, signal: np.ndarray, top: int = 3) -> list[str]:
    """Short human-readable reasons for each row's signal."""
    if hasattr(model, "contributions"):
        out = []
        for i, cls in enumerate(signal):
            contrib = model.contributions(X.iloc[[i]], int(cls)).iloc[0].drop("symbol_id", errors="ignore")
            best = contrib.sort_values(ascending=False).head(top)
            out.append(", ".join(f"{f} ({X.iloc[i][f]:+.3g})" for f in best.index))
        return out
    labels = {"dist_sma_200": "vs 200d avg", "sma_50_200": "50d vs 200d", "ret_60": "60d return", "macd_hist": "MACD"}
    return [
        ", ".join(f"{labels[r]} {'+' if X.iloc[i][r] > 0 else '-'}" for r in RULES)
        for i in range(len(X))
    ]


def write_html_report(path: Path, report: dict, curves: dict[str, pd.DataFrame]) -> None:
    import plotly.graph_objects as go

    fig = go.Figure()
    first = next(iter(curves.values()))
    fig.add_scatter(x=first.index, y=(1 + first["buy_hold"]).cumprod(), name="buy & hold", line=dict(color="#888"))
    for name, daily in curves.items():
        fig.add_scatter(x=daily.index, y=(1 + daily["strategy"]).cumprod(), name=name)
    fig.update_layout(
        title=f"{report['asset_class']} · {report['horizon']}-day horizon · out-of-sample equity (log scale)",
        yaxis_type="log", template="plotly_white", height=500,
    )
    rows = []
    for name, s in report["models"].items():
        st, c = s["strategy"], s["classification"]
        rows.append(
            f"<tr><td>{name}{' ★' if name == report['champion'] else ''}</td>"
            f"<td>{st['cagr']:.1%}</td><td>{st['sharpe']:.2f}</td><td>{st['max_drawdown']:.1%}</td>"
            f"<td>{s['exposure']:.0%}</td><td>{c['accuracy']:.1%}</td><td>{c['precision_buy']:.1%}</td></tr>"
        )
        bh = s["buy_hold"]
    rows.append(f"<tr><td>buy &amp; hold</td><td>{bh['cagr']:.1%}</td><td>{bh['sharpe']:.2f}</td>"
                f"<td>{bh['max_drawdown']:.1%}</td><td>100%</td><td></td><td></td></tr>")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Backtest {report['asset_class']}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse}}td,th{{padding:.3rem .8rem;border-bottom:1px solid #ddd;text-align:right}}
td:first-child,th:first-child{{text-align:left}}</style></head><body>
<h1>Backtest: {report['asset_class']} ({report['horizon']}-day horizon)</h1>
<p>Walk-forward, out-of-sample, {next(iter(report['models'].values()))['start']} to
{next(iter(report['models'].values()))['end']}. Long on Buy, flat otherwise, costs included. ★ = model used for recommendations.</p>
<table><tr><th>model</th><th>CAGR</th><th>Sharpe</th><th>max DD</th><th>exposure</th><th>accuracy</th><th>Buy precision</th></tr>
{''.join(rows)}</table>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}
<p><small>Research and education only. Not financial advice.</small></p></body></html>"""
    path.write_text(html, "utf-8")
