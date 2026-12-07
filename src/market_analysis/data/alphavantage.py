"""Alpha Vantage client: throttling, daily request budget, response normalization.

Free keys get ~25 requests/day and only the latest 100 bars from TIME_SERIES_DAILY
(``outputsize=full`` is premium), so this source supplies recent bars; history comes
from yfinance (see store.py).
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from market_analysis.config import Asset
from market_analysis.data.provider import OHLCV, normalize

BASE_URL = "https://www.alphavantage.co/query"


class AlphaVantageError(RuntimeError):
    pass


class RateLimitError(AlphaVantageError):
    """Daily budget spent or Alpha Vantage refused the call for rate/plan reasons."""


class RequestBudget:
    """Requests used today, persisted so separate CLI runs share one daily budget."""

    def __init__(self, path: Path, daily_limit: int):
        self.path = path
        self.daily_limit = daily_limit

    def _read(self) -> dict:
        today = date.today().isoformat()
        if self.path.exists():
            state = json.loads(self.path.read_text("utf-8"))
            if state.get("date") == today:
                return state
        return {"date": today, "count": 0}

    @property
    def used(self) -> int:
        return self._read()["count"]

    @property
    def remaining(self) -> int:
        return max(0, self.daily_limit - self.used)

    def spend(self) -> None:
        state = self._read()
        state["count"] += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state), "utf-8")

    def exhaust(self) -> None:
        """Alpha Vantage said we're out; stop trying for the rest of the day."""
        state = self._read()
        state["count"] = max(state["count"], self.daily_limit)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state), "utf-8")


class AlphaVantageProvider:
    name = "alphavantage"

    def __init__(
        self,
        api_key: str,
        budget: RequestBudget,
        requests_per_minute: int = 5,
        premium: bool = False,
        session: requests.Session | None = None,
        sleep=time.sleep,
    ):
        self.api_key = api_key
        self.budget = budget
        self.requests_per_minute = requests_per_minute
        self.premium = premium
        self.session = session or requests.Session()
        self._sleep = sleep
        self._recent: deque[float] = deque()

    def supports(self, asset: Asset) -> bool:
        return bool(asset.av)

    def daily(self, asset: Asset, start: date | None = None) -> pd.DataFrame:
        if asset.kind == "crypto":
            payload = self._get(function="DIGITAL_CURRENCY_DAILY", symbol=asset.av, market="USD")
            df = parse_time_series(payload)
        elif asset.kind == "metal":
            payload = self._get(function="GOLD_SILVER_HISTORY", symbol=asset.av, interval="daily")
            df = parse_metal_history(payload)
        else:
            payload = self._get(
                function="TIME_SERIES_DAILY",
                symbol=asset.av,
                outputsize="full" if self.premium else "compact",
            )
            df = parse_time_series(payload)
        if start is not None:
            df = df[df.index >= pd.Timestamp(start)]
        return df

    # -- transport ---------------------------------------------------------

    def _throttle(self) -> None:
        now = time.monotonic()
        while self._recent and now - self._recent[0] > 60:
            self._recent.popleft()
        if len(self._recent) >= self.requests_per_minute:
            self._sleep(60 - (now - self._recent[0]) + 0.5)
        elif self._recent and now - self._recent[-1] < MIN_INTERVAL:
            # Free keys also refuse bursts faster than ~1 request/second.
            self._sleep(MIN_INTERVAL - (now - self._recent[-1]))
        self._recent.append(time.monotonic())

    def _get(self, **params) -> dict:
        for attempt in range(BURST_RETRIES + 1):
            if self.budget.remaining <= 0:
                raise RateLimitError(f"daily Alpha Vantage budget of {self.budget.daily_limit} spent")
            self._throttle()
            resp = self.session.get(BASE_URL, params={**params, "apikey": self.api_key}, timeout=30)
            self.budget.spend()
            resp.raise_for_status()
            payload = resp.json()
            check_payload(payload)
            notice = limit_notice(payload)
            if notice is None:
                return payload
            if is_burst_notice(notice) and attempt < BURST_RETRIES:
                self._sleep(BURST_BACKOFF * (attempt + 1))
                continue
            if not is_burst_notice(notice):
                self.budget.exhaust()
            raise RateLimitError(notice)
        raise AssertionError("unreachable")


MIN_INTERVAL = 1.2  # seconds between requests
BURST_RETRIES = 2
BURST_BACKOFF = 2.0  # seconds, multiplied by attempt number


def limit_notice(payload: dict) -> str | None:
    """The text of a rate-limit / plan notice, if the payload is only that."""
    if len(payload) == 1 and next(iter(payload)) in ("Note", "Information"):
        return str(next(iter(payload.values())))
    return None


def is_burst_notice(text: str) -> bool:
    """Alpha Vantage's per-second refusal (retryable) vs the daily cap (not).

    The burst message also mentions the 25/day limit, so match on 'per second'.
    """
    return "per second" in text.lower() or "spreading out" in text.lower()


def check_payload(payload: dict) -> None:
    """Raise for Alpha Vantage's in-band errors (it answers 200 OK with an error key)."""
    if "Error Message" in payload:
        raise AlphaVantageError(payload["Error Message"])


def _pick_field(fields: list[str], word: str) -> str | None:
    """Choose the key for ``word`` (e.g. 'close'); prefer the USD-quoted one if several."""
    matches = [f for f in fields if word in f.lower()]
    if not matches:
        return None
    usd = [f for f in matches if "usd" in f.lower()]
    return (usd or matches)[0]


def parse_time_series(payload: dict) -> pd.DataFrame:
    """Parse any ``"Time Series (...)"`` payload into OHLCV.

    Handles both ``"1. open"`` and older crypto ``"1a. open (USD)"`` field names.
    """
    key = next((k for k in payload if k.startswith("Time Series")), None)
    if key is None:
        raise AlphaVantageError(f"no time series in response; keys: {list(payload)}")
    series = payload[key]
    if not series:
        return normalize(pd.DataFrame(columns=OHLCV))
    fields = list(next(iter(series.values())).keys())
    mapping = {_pick_field(fields, w): w for w in OHLCV}
    mapping.pop(None, None)
    df = pd.DataFrame.from_dict(series, orient="index")[list(mapping)].rename(columns=mapping)
    return normalize(df)


def parse_metal_history(payload: dict) -> pd.DataFrame:
    """Parse GOLD_SILVER_HISTORY.

    The docs show no sample body, so accept either a "Time Series" dict or a
    ``data`` list of records with a date and a price/value/close field.
    """
    if any(k.startswith("Time Series") for k in payload):
        return parse_time_series(payload)
    records = payload.get("data")
    if not isinstance(records, list):
        raise AlphaVantageError(f"unrecognized metal history response; keys: {list(payload)}")
    df = pd.DataFrame(records)
    date_col = _pick_field(list(df.columns), "date") or _pick_field(list(df.columns), "time")
    if date_col is None:
        raise AlphaVantageError(f"no date field in metal history; columns: {list(df.columns)}")
    out = pd.DataFrame(index=pd.to_datetime(df[date_col]))
    cols = list(df.columns)
    for word in OHLCV:
        src = _pick_field(cols, word)
        if src is not None:
            out[word] = df[src].to_numpy()
    if "close" not in out:
        price = _pick_field(cols, "price") or _pick_field(cols, "value")
        if price is None:
            raise AlphaVantageError(f"no price field in metal history; columns: {cols}")
        out["close"] = df[price].to_numpy()
    return normalize(out)
