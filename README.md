# market-analysis

Buy / Hold / Sell recommendations for:

- **Indices**: S&P 500, Nasdaq-100 and Dow Jones, tracked through the SPY, QQQ and DIA ETFs
- **Stocks**: NASDAQ, S&P 500 and Dow watchlists
- **Crypto**: BTC, ETH, SOL, XRP, ADA, DOGE
- **Metals**: gold, silver, platinum

Each recommendation covers a horizon of 1–20 trading days. It comes with a confidence score, the class probabilities and the top features that drove it. Each model is judged only by **walk-forward, out-of-sample backtests** against buy-and-hold.

> Research and education only. Not financial advice.

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env   # then add your Alpha Vantage key (optional)
```

## Data sources

| Source | Role | Notes |
|---|---|---|
| yfinance | Full price history; platinum | No key needed. Prices are split- and dividend-adjusted. |
| Alpha Vantage | Latest daily bars, gold & silver spot | Free key: 25 requests a day, about 1 a second, and only the last 100 bars of stock history. |

Prices are cached in `data/raw/<source>/<asset_class>/<symbol>.parquet`, and updates are incremental. `ma fetch` updates yfinance for every symbol, then spends the Alpha Vantage request budget on the symbols it updated longest ago. The budget is tracked across runs in `data/state/av_budget.json`.

When both sources have data, the yfinance history is extended with any newer Alpha Vantage bars. Those bars are rescaled at the last date the two sources share, so the series has no jump at the join. Without an API key the system runs on yfinance alone.

To change the watchlists, edit [src/market_analysis/universe.yaml](src/market_analysis/universe.yaml).

## Usage

```powershell
ma fetch                       # download new bars (all asset classes)
ma backtest                    # walk-forward test of baseline vs LightGBM; picks a champion
ma train                       # fit models on all history and save them under models/
ma recommend                   # ranked signals in the terminal
ma dashboard                   # Streamlit UI at http://localhost:8501
```

Common options:
- `-c/--asset-class indices|nasdaq|sp500|dow|crypto|metals` picks one asset class.
- `-h/--horizon N` sets the horizon in days (default 5).
- `ma backtest` also takes `--cost-bps` and `--allow-short`.
- `ma recommend` also takes `--min-confidence 0.5`.

Each backtest writes an HTML report to `reports/backtest_<class>_h<N>.html`.

## How it works

1. **Features** ([features/](src/market_analysis/features)): returns over several windows, volatility, distance from the 20/50/200-day moving averages, RSI, MACD, Bollinger position, ATR, drawdown and volume z-score. Strength relative to the asset class's benchmark is added, and metals also get a gold/silver-ratio z-score. Every feature uses only past data, and a test enforces this.
2. **Labels** ([labels.py](src/market_analysis/labels.py)): the forward return over *h* days, scaled by trailing volatility. A return above +0.5σ is Buy, one below −0.5σ is Sell, anything in between is Hold.
3. **Models** ([models/](src/market_analysis/models)):
   - `baseline`: a rule-based trend and momentum vote.
   - `gbm`: LightGBM pooled across the asset class, with the symbol as a categorical feature and sigmoid-calibrated probabilities.
4. **Backtest** ([backtest/](src/market_analysis/backtest)): an expanding window with yearly test folds. Training rows within *h* days of the test window are dropped, so labels can't leak test-period prices. The strategy goes long on Buy and stays flat otherwise, with costs included. `gbm` is used only if its out-of-sample Sharpe ratio beats the baseline's.
5. **Recommend** ([pipeline.py](src/market_analysis/pipeline.py)): runs the latest bar of every symbol through the champion model. Results go to `data/recommendations/latest_h<N>.parquet`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest
```

The tests run offline, on recorded Alpha Vantage payloads and synthetic price series.
