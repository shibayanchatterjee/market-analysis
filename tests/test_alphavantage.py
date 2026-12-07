import json
from pathlib import Path

import pandas as pd
import pytest

from market_analysis.config import Asset
from market_analysis.data.alphavantage import (
    AlphaVantageError,
    AlphaVantageProvider,
    RateLimitError,
    RequestBudget,
    parse_metal_history,
    parse_time_series,
)

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_parse_equity_daily():
    df = parse_time_series(load("av_daily.json"))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing
    assert df.loc["2026-12-04", "close"] == pytest.approx(604.20)
    assert df.loc["2026-12-02", "volume"] == 45_500_000


def test_parse_crypto_prefers_usd_fields():
    df = parse_time_series(load("av_crypto_legacy.json"))
    assert df.loc["2026-12-04", "close"] == pytest.approx(99550)
    assert df.loc["2026-12-03", "open"] == pytest.approx(97900)


def test_parse_metal_records():
    df = parse_metal_history(load("av_metal.json"))
    assert df.index.max() == pd.Timestamp("2026-12-06")  # real response shape, trimmed
    assert df["close"].iloc[-1] == pytest.approx(3809.9606850157)
    # Close-only series: OHL filled from close so features can still be computed.
    assert df["high"].iloc[-1] == df["close"].iloc[-1]


def test_parse_errors():
    with pytest.raises(AlphaVantageError):
        parse_time_series({"Meta Data": {}})


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return FakeResponse(self.payloads.pop(0))


def make_provider(tmp_path, payloads, limit=25, premium=False):
    session = FakeSession(payloads)
    budget = RequestBudget(tmp_path / "budget.json", limit)
    return AlphaVantageProvider("KEY", budget, premium=premium, session=session, sleep=lambda s: None), session


def test_equity_request_uses_compact_on_free_key(tmp_path):
    provider, session = make_provider(tmp_path, [load("av_daily.json")])
    df = provider.daily(Asset("SPY", "indices", av="SPY"))
    assert len(df) == 3
    assert session.calls[0]["function"] == "TIME_SERIES_DAILY"
    assert session.calls[0]["outputsize"] == "compact"
    assert provider.budget.used == 1


def test_crypto_and_metal_endpoints(tmp_path):
    provider, session = make_provider(tmp_path, [load("av_crypto_legacy.json"), load("av_metal.json")])
    provider.daily(Asset("BTC", "crypto", kind="crypto", av="BTC"))
    provider.daily(Asset("GOLD", "metals", kind="metal", av="GOLD"))
    assert session.calls[0]["function"] == "DIGITAL_CURRENCY_DAILY"
    assert session.calls[0]["market"] == "USD"
    assert session.calls[1] == {"function": "GOLD_SILVER_HISTORY", "symbol": "GOLD", "interval": "daily", "apikey": "KEY"}


def test_rate_limit_message_exhausts_budget(tmp_path):
    provider, _ = make_provider(tmp_path, [{"Information": "We have detected your API key ... rate limit is 25 requests per day."}])
    with pytest.raises(RateLimitError):
        provider.daily(Asset("SPY", "indices", av="SPY"))
    assert provider.budget.remaining == 0


def test_budget_blocks_requests_without_calling(tmp_path):
    provider, session = make_provider(tmp_path, [load("av_daily.json")], limit=0)
    with pytest.raises(RateLimitError):
        provider.daily(Asset("SPY", "indices", av="SPY"))
    assert session.calls == []


BURST = {"Information": "Thank you for using Alpha Vantage! Please consider spreading out your free API requests "
                        "more sparingly (1 request per second). ... lift the free key rate limit (25 requests per day)"}


def test_burst_notice_is_retried_not_treated_as_daily_cap(tmp_path):
    provider, session = make_provider(tmp_path, [BURST, load("av_daily.json")])
    df = provider.daily(Asset("SPY", "indices", av="SPY"))
    assert len(df) == 3
    assert len(session.calls) == 2
    assert provider.budget.remaining == 23  # both calls counted, budget not exhausted


def test_repeated_burst_notice_gives_up_without_exhausting(tmp_path):
    provider, _ = make_provider(tmp_path, [BURST, BURST, BURST])
    with pytest.raises(RateLimitError):
        provider.daily(Asset("SPY", "indices", av="SPY"))
    assert provider.budget.remaining == 22


def test_requests_are_spaced_at_least_a_second(tmp_path):
    sleeps = []
    session = FakeSession([load("av_daily.json"), load("av_daily.json")])
    provider = AlphaVantageProvider("KEY", RequestBudget(tmp_path / "b.json", 25), session=session, sleep=sleeps.append)
    provider.daily(Asset("SPY", "indices", av="SPY"))
    provider.daily(Asset("QQQ", "indices", av="QQQ"))
    assert len(sleeps) == 1 and sleeps[0] > 1.0
