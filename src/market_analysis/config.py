"""Settings (from env / .env) and the symbol universe."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    alphavantage_api_key: str = ""
    ma_daily_request_budget: int = 25
    ma_requests_per_minute: int = 5
    ma_premium: bool = False
    ma_use_alphavantage: bool = True
    ma_use_yfinance: bool = True
    ma_home: Path = Path(".")

    @property
    def data_dir(self) -> Path:
        return self.ma_home / "data"

    @property
    def models_dir(self) -> Path:
        return self.ma_home / "models"

    @property
    def reports_dir(self) -> Path:
        return self.ma_home / "reports"

    @property
    def alphavantage_enabled(self) -> bool:
        return self.ma_use_alphavantage and bool(self.alphavantage_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@dataclass(frozen=True)
class Asset:
    """One tradable symbol and how to request it from each source."""

    symbol: str
    asset_class: str
    name: str = ""
    kind: str = "equity"  # equity | crypto | metal
    av: str | None = None  # Alpha Vantage symbol; None = not available there
    yf: str | None = None  # yfinance ticker; None = not available there


@dataclass
class Universe:
    assets: list[Asset] = field(default_factory=list)

    @property
    def asset_classes(self) -> list[str]:
        return list(dict.fromkeys(a.asset_class for a in self.assets))

    def by_class(self, asset_class: str | None) -> list[Asset]:
        if asset_class is None:
            return list(self.assets)
        found = [a for a in self.assets if a.asset_class == asset_class]
        if not found:
            raise KeyError(f"unknown asset class {asset_class!r}; have {self.asset_classes}")
        return found

    def get(self, symbol: str) -> Asset:
        for a in self.assets:
            if a.symbol.upper() == symbol.upper():
                return a
        raise KeyError(f"symbol {symbol!r} not in universe")


def load_universe(path: Path | None = None) -> Universe:
    if path is None:
        text = resources.files("market_analysis").joinpath("universe.yaml").read_text("utf-8")
    else:
        text = Path(path).read_text("utf-8")
    raw = yaml.safe_load(text)
    assets: list[Asset] = []
    for asset_class, spec in raw.items():
        kind = spec.get("kind", "equity")
        for entry in spec["symbols"]:
            if isinstance(entry, str):
                entry = {"symbol": entry}
            sym = entry["symbol"]
            assets.append(
                Asset(
                    symbol=sym,
                    asset_class=asset_class,
                    name=entry.get("name", sym),
                    kind=entry.get("kind", kind),
                    av=entry.get("av", sym),
                    yf=entry.get("yf", sym),
                )
            )
    return Universe(assets)
