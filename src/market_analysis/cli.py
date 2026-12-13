"""`ma` command line: fetch, backtest, train, recommend, dashboard."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from market_analysis.pipeline import DEFAULT_HORIZON, Context

app = typer.Typer(add_completion=False, help="Buy/Hold/Sell recommendations for stocks, indices, crypto and metals.")
console = Console()

ClassOpt = typer.Option(None, "--asset-class", "-c", help="indices, nasdaq, sp500, dow, crypto, metals (default: all)")
HorizonOpt = typer.Option(DEFAULT_HORIZON, "--horizon", "-h", min=1, max=20, help="Forecast horizon in trading days")
ModelsOpt = typer.Option(None, "--model", "-m", help="baseline and/or gbm (default: both)")


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")):
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")


def _classes(ctx: Context, asset_class: Optional[str]) -> list[str]:
    return [asset_class] if asset_class else ctx.universe.asset_classes


@app.command()
def fetch(
    asset_class: Optional[str] = ClassOpt,
    symbols: Optional[list[str]] = typer.Option(None, "--symbol", "-s", help="Specific symbols (repeatable)"),
    force: bool = typer.Option(False, help="Re-query Alpha Vantage even if already updated today"),
):
    """Download new daily bars into the local cache (incremental)."""
    ctx = Context()
    assets = [ctx.universe.get(s) for s in symbols] if symbols else ctx.universe.by_class(asset_class)
    sources = ", ".join(p.name for p in ctx.store.providers) or "none"
    console.print(f"Sources: {sources}")
    if not ctx.settings.alphavantage_enabled:
        console.print("[yellow]Alpha Vantage off (no ALPHAVANTAGE_API_KEY in .env); using yfinance only.[/]")
    results, note = ctx.fetch(assets, force=force)
    table = Table("symbol", "source", "new rows", "status")
    for r in results:
        table.add_row(r.symbol, r.source, str(r.new_rows), f"[red]{r.error}[/]" if r.error else "ok")
    console.print(table)
    if note:
        console.print(f"[yellow]{note}[/]")


@app.command()
def backtest(
    asset_class: Optional[str] = ClassOpt,
    horizon: int = HorizonOpt,
    models: Optional[list[str]] = ModelsOpt,
    cost_bps: float = typer.Option(5.0, help="Transaction cost per position change, basis points"),
    allow_short: bool = typer.Option(False, help="Go short on Sell signals instead of flat"),
):
    """Walk-forward out-of-sample backtest; picks the model used for recommendations."""
    ctx = Context()
    for cls in _classes(ctx, asset_class):
        try:
            report = ctx.backtest(cls, horizon, models, cost_bps=cost_bps, allow_short=allow_short)
        except ValueError as exc:
            console.print(f"[red]{cls}: {exc}[/]")
            continue
        first = next(iter(report["models"].values()))
        table = Table("model", "CAGR", "Sharpe", "max DD", "exposure", "accuracy", "Buy precision",
                      title=f"{cls} · h={horizon} · {first['start']} → {first['end']}")
        for name, s in report["models"].items():
            st, c = s["strategy"], s["classification"]
            star = " ★" if name == report["champion"] else ""
            table.add_row(f"{name}{star}", f"{st['cagr']:.1%}", f"{st['sharpe']:.2f}", f"{st['max_drawdown']:.1%}",
                          f"{s['exposure']:.0%}", f"{c['accuracy']:.1%}", f"{c['precision_buy']:.1%}")
        bh = first["buy_hold"]
        table.add_row("buy & hold", f"{bh['cagr']:.1%}", f"{bh['sharpe']:.2f}", f"{bh['max_drawdown']:.1%}", "100%", "", "")
        console.print(table)
        console.print(f"Report: {ctx.settings.reports_dir / f'backtest_{cls}_h{horizon}.html'}\n")


@app.command()
def train(asset_class: Optional[str] = ClassOpt, horizon: int = HorizonOpt, models: Optional[list[str]] = ModelsOpt):
    """Fit models on all available history and save them."""
    ctx = Context()
    for cls in _classes(ctx, asset_class):
        try:
            saved = ctx.train(cls, horizon, models)
        except ValueError as exc:
            console.print(f"[red]{cls}: {exc}[/]")
            continue
        champ = ctx.registry.champion(cls, horizon)
        console.print(f"{cls}: saved {', '.join(saved)} · recommendations use [bold]{champ}[/]")


@app.command()
def recommend(
    asset_class: Optional[str] = ClassOpt,
    horizon: int = HorizonOpt,
    min_confidence: float = typer.Option(0.0, help="Hide rows below this confidence"),
):
    """Print ranked Buy/Hold/Sell recommendations from the latest data."""
    ctx = Context()
    recs = ctx.recommend(asset_class, horizon)
    if recs.empty:
        console.print("[red]No recommendations: fetch data first (`ma fetch`).[/]")
        raise typer.Exit(1)
    recs = recs[recs["confidence"] >= min_confidence]
    colors = {"Buy": "green", "Sell": "red", "Hold": "white"}
    for cls, group in recs.groupby("asset_class", sort=False):
        table = Table(title=f"{cls} · {group['model'].iloc[0]} · {horizon}-day horizon")
        for col in ("symbol", "as of", "close", "signal", "conf.", "P(buy)", "P(sell)"):
            table.add_column(col, no_wrap=True, justify="left" if col in ("symbol", "signal") else "right")
        table.add_column("top drivers")
        for r in group.itertuples():
            c = colors[r.signal]
            drivers = re.sub(r" \([^)]*\)", "", r.drivers)  # names only; values are in the dashboard
            table.add_row(r.symbol, str(r.as_of), f"{r.close:,.2f}", f"[{c}]{r.signal}[/]", f"{r.confidence:.0%}",
                          f"{r.p_buy:.0%}", f"{r.p_sell:.0%}", drivers)
        console.print(table)
    console.print("[dim]Research and education only. Not financial advice.[/]")


@app.command()
def dashboard(port: int = typer.Option(8501)):
    """Launch the Streamlit dashboard."""
    script = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port)], check=False)


if __name__ == "__main__":
    app()
