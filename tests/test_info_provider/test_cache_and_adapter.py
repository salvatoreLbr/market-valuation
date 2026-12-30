"""TTL cache, cached Yahoo helpers/adapter and lazy prices in BackTesting.

No network, no real DB: yahooquery is replaced by fakes, the DB engine by an
in-memory SQLite engine (only to allow importing ``backtesting_strategy``).
"""

import ast
import importlib
import inspect
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import sqlalchemy
import streamlit as st

from market_valuation.info_provider import cache as cache_module
from market_valuation.info_provider import get_info_yahoo as gy
from market_valuation.info_provider.cache import (
    TTLCache,
    clear_all_caches,
    ttl_cache,
)


def import_offline(module_name: str):
    """Import a module that touches the DB at import time, without a DB."""
    if not st.secrets.load_if_toml_exists():
        st.secrets._secrets = {}
    real_create_engine = sqlalchemy.create_engine
    with mock.patch(
        "sqlalchemy.create_engine",
        lambda *args, **kwargs: real_create_engine("sqlite://"),
    ):
        return importlib.import_module(module_name)


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_all_caches()
    yield
    clear_all_caches()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock_obj(monkeypatch) -> FakeClock:
    clock_obj = FakeClock()
    monkeypatch.setattr(cache_module.time, "monotonic", clock_obj)
    return clock_obj


#########################
#### TTLCache ###########
#########################
def test_ttl_cache_expiry(clock_obj):
    cache_obj = TTLCache(ttl_seconds=10, max_size=4)
    cache_obj.set("a", 1)
    assert cache_obj.get("a") == (True, 1)
    clock_obj.now += 9.999
    assert cache_obj.get("a") == (True, 1)
    clock_obj.now += 0.001  # exactly at expiry -> expired
    assert cache_obj.get("a") == (False, None)
    assert len(cache_obj) == 0
    assert cache_obj.get("missing") == (False, None)


def test_ttl_cache_set_refreshes_expiry(clock_obj):
    cache_obj = TTLCache(ttl_seconds=10)
    cache_obj.set("a", 1)
    clock_obj.now += 8
    cache_obj.set("a", 2)
    clock_obj.now += 8
    assert cache_obj.get("a") == (True, 2)


def test_ttl_cache_lru_eviction():
    cache_obj = TTLCache(ttl_seconds=100, max_size=2)
    cache_obj.set("a", 1)
    cache_obj.set("b", 2)
    assert cache_obj.get("a") == (True, 1)  # "a" becomes most recently used
    cache_obj.set("c", 3)
    assert cache_obj.get("b") == (False, None)
    assert cache_obj.get("a") == (True, 1)
    assert cache_obj.get("c") == (True, 3)
    assert len(cache_obj) == 2
    cache_obj.set("a", 10)  # update moves "a" to the end
    cache_obj.set("d", 4)
    assert cache_obj.get("c") == (False, None)
    assert cache_obj.get("a") == (True, 10)


def test_ttl_cache_none_value_is_a_hit():
    cache_obj = TTLCache(ttl_seconds=100)
    cache_obj.set("a", None)
    assert cache_obj.get("a") == (True, None)


def test_ttl_cache_thread_safety():
    cache_obj = TTLCache(ttl_seconds=100, max_size=50)

    def worker(offset: int) -> int:
        max_len = 0
        for i in range(2000):
            key = (offset * 7 + i) % 120
            cache_obj.set(key, i)
            cache_obj.get((key + 3) % 120)
            max_len = max(max_len, len(cache_obj))
        return max_len

    with ThreadPoolExecutor(max_workers=8) as executor_obj:
        max_len_list = list(executor_obj.map(worker, range(8)))  # re-raises errors
    assert max(max_len_list) <= 50
    assert len(cache_obj) == 50


#########################
#### ttl_cache decorator
#########################
CALL_COUNT_DICT: dict = {}


def _count(name: str) -> None:
    CALL_COUNT_DICT[name] = CALL_COUNT_DICT.get(name, 0) + 1


@pytest.fixture(autouse=True)
def _reset_counts():
    CALL_COUNT_DICT.clear()


@ttl_cache(100)
def cached_add(x, y=0):
    _count("add")
    return x + y


@ttl_cache(100)
def cached_nested_list(key):
    _count("nested")
    return [{"key": key, "values": [1, 2]}]


@ttl_cache(100)
def cached_frame(n):
    _count("frame")
    return pd.DataFrame({"a": np.arange(n, dtype=float)})


@ttl_cache(100, copy_result=False)
def cached_no_copy(key):
    _count("nocopy")
    return {"key": key}


@ttl_cache(100, cache_if=lambda value: isinstance(value, list))
def cached_only_lists(value, as_list=False):
    _count("only_lists")
    return list(value) if as_list else value


FAIL_STATE_DICT = {"fail": True}


@ttl_cache(100)
def cached_may_fail(key):
    _count("may_fail")
    if FAIL_STATE_DICT["fail"]:
        raise RuntimeError("boom")
    return key


@ttl_cache(10)
def cached_short_ttl(key):
    _count("short")
    return key


class Provider:
    def __init__(self, name: str) -> None:
        self.name = name

    @ttl_cache(100)
    def fetch(self, key):
        _count("method")
        return f"{self.name}:{key}"

    @staticmethod
    @ttl_cache(100)
    def static_fetch(key):
        _count("static")
        return key


class ClsProvider:
    @classmethod
    @ttl_cache(100)
    def fetch(cls, key):
        _count("cls")
        return f"{cls.__name__}:{key}"


class SubClsProvider(ClsProvider):
    pass


def test_decorator_caches_by_args_and_kwargs():
    assert cached_add(1, 2) == 3
    assert cached_add(1, 2) == 3
    assert CALL_COUNT_DICT["add"] == 1
    assert cached_add(1, y=2) == 3  # positional vs keyword: distinct keys
    assert cached_add(2, 2) == 4
    assert CALL_COUNT_DICT["add"] == 3
    assert cached_add(1, y=2) == 3
    assert CALL_COUNT_DICT["add"] == 3


def test_decorator_kwargs_order_insensitive():
    assert cached_add(x=1, y=2) == 3
    assert cached_add(y=2, x=1) == 3
    assert CALL_COUNT_DICT["add"] == 1


def test_decorator_method_shares_cache_across_instances():
    assert Provider("first").fetch("k") == "first:k"
    # self excluded from the key: the second instance gets the shared value
    assert Provider("second").fetch("k") == "first:k"
    assert CALL_COUNT_DICT["method"] == 1
    assert Provider("second").fetch("other") == "second:other"
    assert CALL_COUNT_DICT["method"] == 2


def test_decorator_returns_deep_copies():
    first_list = cached_nested_list("a")
    first_list[0]["values"].append(99)
    first_list.append("junk")
    second_list = cached_nested_list("a")
    assert second_list == [{"key": "a", "values": [1, 2]}]
    assert second_list is not cached_nested_list("a")
    assert CALL_COUNT_DICT["nested"] == 1


def test_decorator_returns_dataframe_copies():
    first_df = cached_frame(3)
    first_df.loc[0, "a"] = -1.0
    first_df["b"] = 1
    second_df = cached_frame(3)
    pd.testing.assert_frame_equal(
        second_df, pd.DataFrame({"a": np.arange(3, dtype=float)})
    )
    assert CALL_COUNT_DICT["frame"] == 1


def test_decorator_no_copy_returns_same_object():
    first_dict = cached_no_copy("a")
    assert cached_no_copy("a") is first_dict
    assert CALL_COUNT_DICT["nocopy"] == 1


def test_decorator_does_not_cache_exceptions():
    FAIL_STATE_DICT["fail"] = True
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cached_may_fail("a")
    assert CALL_COUNT_DICT["may_fail"] == 2
    FAIL_STATE_DICT["fail"] = False
    assert cached_may_fail("a") == "a"
    assert cached_may_fail("a") == "a"
    assert CALL_COUNT_DICT["may_fail"] == 3


def test_decorator_cache_if_rejects():
    assert cached_only_lists("error") == "error"
    assert cached_only_lists("error") == "error"
    assert CALL_COUNT_DICT["only_lists"] == 2
    assert len(cached_only_lists.cache_obj) == 0
    assert cached_only_lists((1, 2), as_list=True) == [1, 2]
    assert cached_only_lists((1, 2), as_list=True) == [1, 2]
    assert CALL_COUNT_DICT["only_lists"] == 3
    assert len(cached_only_lists.cache_obj) == 1


def test_decorator_ttl_expiry(clock_obj):
    assert cached_short_ttl("a") == "a"
    clock_obj.now += 5
    assert cached_short_ttl("a") == "a"
    assert CALL_COUNT_DICT["short"] == 1
    clock_obj.now += 5
    assert cached_short_ttl("a") == "a"
    assert CALL_COUNT_DICT["short"] == 2


def test_clear_all_caches():
    cached_add(1, 2)
    cached_no_copy("a")
    assert len(cached_add.cache_obj) == 1
    clear_all_caches()
    assert len(cached_add.cache_obj) == 0
    assert len(cached_no_copy.cache_obj) == 0
    cached_add(1, 2)
    assert CALL_COUNT_DICT["add"] == 2


def test_decorator_staticmethod_first_argument_in_key():
    assert Provider.static_fetch("a") == "a"
    assert Provider.static_fetch("b") == "b"
    assert Provider("x").static_fetch("b") == "b"
    assert CALL_COUNT_DICT["static"] == 2


def test_decorator_nested_function_first_argument_in_key():
    @ttl_cache(100)
    def nested_fetch(key, suffix=""):
        _count("nested_fn")
        return key + suffix

    assert nested_fetch("a") == "a"
    assert nested_fetch("b") == "b"
    assert nested_fetch("a") == "a"
    assert nested_fetch("a", suffix="!") == "a!"
    assert CALL_COUNT_DICT["nested_fn"] == 3


def test_decorator_classmethod_drops_cls():
    assert ClsProvider.fetch("k") == "ClsProvider:k"
    assert SubClsProvider.fetch("k") == "ClsProvider:k"  # cls excluded: shared
    assert CALL_COUNT_DICT["cls"] == 1


#########################
#### Fake yahooquery ####
#########################
YQ_CALL_LIST: list = []


def _statement_df(prefix_dict: dict) -> pd.DataFrame:
    """Two years x two currencies, plus a TTM row; values encode currency."""
    row_list = []
    for currency, base in (("EUR", 1e6), ("USD", 2e6)):
        for year in (2022, 2023):
            row_dict = {
                "symbol": "TST",
                "asOfDate": pd.Timestamp(year, 12, 31),
                "periodType": "12M",
                "currencyCode": currency,
            }
            for col_name in prefix_dict:
                row_dict[col_name] = base * (year - 2021)
            row_list.append(row_dict)
        ttm_dict = dict(
            row_list[-1], periodType="TTM", asOfDate=pd.Timestamp(2024, 6, 30)
        )
        row_list.append(ttm_dict)
    return pd.DataFrame(row_list).set_index("symbol")


BALANCE_COLUMN_DICT = {
    "CashAndCashEquivalents": 1,
    "Inventory": 1,
    "CommonStock": 1,
    "LongTermDebt": 1,
    "WorkingCapital": 1,
    "NetDebt": 1,
}
CASH_FLOW_COLUMN_DICT = {"CapitalExpenditure": 1, "FreeCashFlow": 1}
INCOME_COLUMN_DICT = {
    "TotalRevenue": 1,
    "CostOfRevenue": 1,
    "EBIT": 1,
    "NetIncome": 1,
}


class FakeTicker:
    module_payload_dict: ClassVar[dict] = {}
    history_payload_obj = None

    def __init__(self, ticker: str) -> None:
        YQ_CALL_LIST.append(("Ticker", ticker, {}))
        self.ticker = ticker
        self.session = SimpleNamespace(cookies={})
        self.crumb = "crumb"

    def balance_sheet(self, **kwargs):
        YQ_CALL_LIST.append(("balance_sheet", self.ticker, kwargs))
        return _statement_df(BALANCE_COLUMN_DICT)

    def cash_flow(self, **kwargs):
        YQ_CALL_LIST.append(("cash_flow", self.ticker, kwargs))
        return _statement_df(CASH_FLOW_COLUMN_DICT)

    def income_statement(self, **kwargs):
        YQ_CALL_LIST.append(("income_statement", self.ticker, kwargs))
        return _statement_df(INCOME_COLUMN_DICT)

    def history(self, **kwargs):
        YQ_CALL_LIST.append(("history", self.ticker, kwargs))
        if FakeTicker.history_payload_obj is not None:
            return FakeTicker.history_payload_obj
        index_obj = pd.MultiIndex.from_tuples(
            [(self.ticker, datetime(2024, 1, d)) for d in (2, 3, 4)],
            names=["symbol", "date"],
        )
        return pd.DataFrame(
            {"high": [2.0, 3.0, 4.0], "low": [1.0, 2.0, 3.0], "close": [1.5, 2.5, 3.5]},
            index=index_obj,
        )

    @property
    def key_stats(self):
        YQ_CALL_LIST.append(("key_stats", self.ticker, {}))
        return FakeTicker.module_payload_dict.get(
            "key_stats",
            {
                self.ticker: {
                    "enterpriseValue": 5e9,
                    "floatShares": 1e8,
                    "sharesOutstanding": 2e8,
                    "beta": 1.2,
                    "52WeekChange": 0.1,
                    "notAVoice": 3,
                }
            },
        )

    @property
    def summary_profile(self):
        YQ_CALL_LIST.append(("summary_profile", self.ticker, {}))
        return FakeTicker.module_payload_dict.get(
            "summary_profile",
            {self.ticker: {"country": "Italy", "sector": "Tech", "zip": "00100"}},
        )


def fake_search(query, country=None):
    YQ_CALL_LIST.append(("search", query, {"country": country}))
    return {"quotes": [{"symbol": "TST", "shortname": "Test", "score": 1.0}]}


@pytest.fixture(autouse=True)
def fake_yq(monkeypatch):
    YQ_CALL_LIST.clear()
    FakeTicker.module_payload_dict = {}
    FakeTicker.history_payload_obj = None
    monkeypatch.setattr(gy.yq, "Ticker", FakeTicker)
    monkeypatch.setattr(gy.yq, "search", fake_search)
    yield


def calls_of(kind: str) -> list:
    return [call_tuple for call_tuple in YQ_CALL_LIST if call_tuple[0] == kind]


#########################
#### Cached helpers #####
#########################
def test_truthy_kwargs():
    assert gy._truthy_kwargs(frequency="q", trailing=False, period=None) == {
        "frequency": "q"
    }
    assert gy._truthy_kwargs(trailing=True, interval="") == {"trailing": True}
    assert gy._truthy_kwargs() == {}


def test_no_eval_in_yahoo_adapter():
    tree_obj = ast.parse(Path(gy.__file__).read_text())
    eval_list = [
        node_obj
        for node_obj in ast.walk(tree_obj)
        if isinstance(node_obj, ast.Call)
        and isinstance(node_obj.func, ast.Name)
        and node_obj.func.id in {"eval", "exec"}
    ]
    assert eval_list == []


def test_search_quotes_cached_and_copied():
    first_list = gy._search_quotes("Test", "Italy")
    first_list[0]["symbol"] = "CHANGED"
    second_list = gy._search_quotes("Test", "Italy")
    assert second_list[0]["symbol"] == "TST"
    assert len(calls_of("search")) == 1
    gy._search_quotes("Test", None)
    assert len(calls_of("search")) == 2


def test_search_quotes_error_not_cached(monkeypatch):
    monkeypatch.setattr(gy.yq, "search", lambda query, country=None: {"error": "x"})
    for _ in range(2):
        with pytest.raises(KeyError):
            gy._search_quotes("Test", None)
    monkeypatch.setattr(gy.yq, "search", fake_search)
    assert gy._search_quotes("Test", None)[0]["symbol"] == "TST"


def test_find_ticker_uses_cache():
    adapter_obj = gy.YahooQueryAdapter()
    first_df = adapter_obj.find_ticker("Test")
    second_df = adapter_obj.find_ticker("Test")
    pd.testing.assert_frame_equal(first_df, second_df)
    assert "score" not in first_df.columns and "symbol" in first_df.columns
    assert len(calls_of("search")) == 1


def test_ticker_obj_cached_without_copy():
    first_obj = gy._ticker_obj("TST")
    assert gy._ticker_obj("TST") is first_obj
    assert gy.YahooQueryAdapter().get_ticker("TST") is first_obj
    assert len(calls_of("Ticker")) == 1
    assert gy._ticker_obj("OTHER") is not first_obj


def test_fetch_statement_kinds_and_kwargs():
    for kind in ("balance_sheet", "cash_flow", "income_statement"):
        gy._fetch_statement("TST", kind)
        gy._fetch_statement("TST", kind)
        assert len(calls_of(kind)) == 1
    gy._fetch_statement("TST", "balance_sheet", frequency="q")
    assert calls_of("balance_sheet")[-1][2] == {"frequency": "q"}
    assert len(calls_of("balance_sheet")) == 2
    assert len(calls_of("Ticker")) == 1


def test_fetch_statement_non_dataframe_not_cached(monkeypatch):
    error_payload = "No fundamentals data found"
    monkeypatch.setattr(
        FakeTicker,
        "balance_sheet",
        lambda self, **kwargs: _count("bs") or error_payload,
    )
    assert gy._fetch_statement("TST", "balance_sheet") == error_payload
    assert gy._fetch_statement("TST", "balance_sheet") == error_payload
    assert CALL_COUNT_DICT["bs"] == 2


@pytest.mark.parametrize(
    "method_name,kind",
    [
        ("get_balance_sheet", "balance_sheet"),
        ("get_cash_flow", "cash_flow"),
        ("get_income_statement", "income_statement"),
    ],
)
def test_statements_one_request_across_currencies(method_name, kind):
    adapter_obj = gy.YahooQueryAdapter()
    eur_list = getattr(adapter_obj, method_name)("TST", currency="EUR")
    usd_list = getattr(adapter_obj, method_name)("TST", currency="USD")
    assert len(calls_of(kind)) == 1
    assert calls_of(kind)[0][2] == {}
    # TTM row removed, one element per year
    assert sorted(obj.year for obj in eur_list) == [2022, 2023]
    assert sorted(obj.year for obj in usd_list) == [2022, 2023]
    with pytest.raises(gy.CurrencyMissing):
        getattr(adapter_obj, method_name)("TST", currency="JPY")
    assert len(calls_of(kind)) == 1


def test_statement_values_per_currency():
    adapter_obj = gy.YahooQueryAdapter()
    eur_dict = {
        obj.year: obj for obj in adapter_obj.get_balance_sheet("TST", currency="EUR")
    }
    usd_dict = {
        obj.year: obj for obj in adapter_obj.get_balance_sheet("TST", currency="USD")
    }
    # Assets divides by 1e6: EUR base 1e6, USD base 2e6, scaled by (year - 2021)
    assert eur_dict[2023].assets.cash_and_equivalents == pytest.approx(2.0)
    assert usd_dict[2023].assets.cash_and_equivalents == pytest.approx(4.0)
    assert eur_dict[2022].assets.cash_and_equivalents == pytest.approx(1.0)
    cash_flow_list = adapter_obj.get_cash_flow("TST", currency="USD")
    assert {obj.year: obj.capital_expenditure for obj in cash_flow_list} == {
        2022: pytest.approx(2.0),
        2023: pytest.approx(4.0),
    }


def test_statement_trailing_false_not_passed():
    adapter_obj = gy.YahooQueryAdapter()
    adapter_obj.get_balance_sheet("TST", frequency="a", trailing=False)
    assert calls_of("balance_sheet")[0][2] == {"frequency": "a"}
    adapter_obj.get_balance_sheet("TST", frequency="a", trailing=True)
    assert calls_of("balance_sheet")[1][2] == {"frequency": "a", "trailing": True}


@pytest.mark.parametrize(
    "ticker,call_kwargs_dict,expected_kwargs_dict",
    [
        ("ENI.MI", {"period": None}, {"interval": "1d", "start": "2002-01-01"}),
        ("AAPL", {"period": None}, {"interval": "1d", "start": "1984-01-01"}),
        ("AAPL", {}, {"period": "max", "interval": "1d"}),
        ("ENI.MI", {}, {"period": "max", "interval": "1d"}),
        (
            "ENI.MI",
            {"period": None, "start": "2010-01-01"},
            {"interval": "1d", "start": "2010-01-01"},
        ),
        (
            "AAPL",
            {"period": "5y", "interval": "1wk", "adj_ohlc": False},
            {"period": "5y", "interval": "1wk"},
        ),
    ],
)
def test_historical_prices_default_start(
    ticker, call_kwargs_dict, expected_kwargs_dict
):
    gy.YahooQueryAdapter().get_historical_prices(ticker, **call_kwargs_dict)
    assert calls_of("history")[0][2] == expected_kwargs_dict


def test_historical_prices_cached_and_dates_cast():
    adapter_obj = gy.YahooQueryAdapter()
    first_df = adapter_obj.get_historical_prices("TST", period="max")
    first_df.loc[0, "close"] = -1.0
    second_df = adapter_obj.get_historical_prices("TST", period="max")
    assert len(calls_of("history")) == 1
    assert second_df.loc[0, "close"] == 1.5
    assert [type(x) for x in second_df.date] == [type(datetime(2024, 1, 2).date())] * 3
    adapter_obj.get_historical_prices("TST", period="1y")
    assert len(calls_of("history")) == 2


def test_fetch_history_caches_dataframes_only():
    FakeTicker.history_payload_obj = {"TST": "No data found, symbol may be delisted"}
    assert isinstance(gy._fetch_history("TST", period="max"), dict)
    gy._fetch_history("TST", period="max")
    assert len(calls_of("history")) == 2
    FakeTicker.history_payload_obj = None
    gy._fetch_history("TST", period="max")
    gy._fetch_history("TST", period="max")
    assert len(calls_of("history")) == 3


@pytest.mark.parametrize("module", ["key_stats", "summary_profile"])
def test_fetch_module_cached(module):
    first_dict = gy._fetch_module("TST", module)
    first_dict["TST"]["injected"] = 1
    second_dict = gy._fetch_module("TST", module)
    assert "injected" not in second_dict["TST"]
    assert len(calls_of(module)) == 1


@pytest.mark.parametrize(
    "payload_dict",
    [
        {"TST": "Quote not found for ticker symbol: TST"},
        {"TST": {"a": 1}, "BAD": "error"},
        {},
    ],
)
def test_fetch_module_error_payload_not_cached(payload_dict):
    FakeTicker.module_payload_dict = {"key_stats": payload_dict}
    gy._fetch_module("TST", "key_stats")
    gy._fetch_module("TST", "key_stats")
    assert len(calls_of("key_stats")) == 2


def test_get_info_and_summary_profile_use_cache():
    adapter_obj = gy.YahooQueryAdapter()
    info_obj = adapter_obj.get_info("TST")
    adapter_obj.get_info("TST")
    assert len(calls_of("key_stats")) == 1
    assert info_obj.shares_outstanding == pytest.approx(200.0)
    assert info_obj.beta == 1.2 and info_obj.yearly_change == 0.1
    profile_dict = adapter_obj.get_summary_profile("TST")
    adapter_obj.get_summary_profile("TST")
    assert profile_dict == {"country": "Italy", "sector": "Tech"}
    assert len(calls_of("summary_profile")) == 1
    assert len(calls_of("Ticker")) == 1


def test_get_info_error_payload_retried():
    FakeTicker.module_payload_dict = {"key_stats": {"TST": "Quote not found"}}
    adapter_obj = gy.YahooQueryAdapter()
    for _ in range(2):
        with pytest.raises(AttributeError):
            adapter_obj.get_info("TST")
    assert len(calls_of("key_stats")) == 2
    FakeTicker.module_payload_dict = {}
    assert adapter_obj.get_info("TST").beta == 1.2


#########################
#### BackTesting lazy ###
#########################
class StopAfterPrices(Exception):
    pass


class FakeCompany:
    def __init__(self, n_rows: int = 1000, ticker: str = "TST") -> None:
        self.ticker = ticker
        self.n_rows = n_rows
        self.price_call_list = []

    def get_historical_prices(self, **kwargs) -> pd.DataFrame:
        self.price_call_list.append(kwargs)
        close_array = 100 + np.arange(self.n_rows, dtype=float)
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=self.n_rows).date,
                "high": close_array + 1,
                "low": close_array - 1,
                "close": close_array,
            }
        )

    def get_info(self, *args, **kwargs):
        raise StopAfterPrices()


@pytest.fixture(scope="module")
def backtesting_module():
    return import_offline("market_valuation.single_name.backtesting_strategy")


def test_backtesting_constructor_does_not_download(backtesting_module):
    company_obj = FakeCompany()
    backtest_obj = backtesting_module.BackTesting(
        company=company_obj, data_gateway=None
    )
    assert company_obj.price_call_list == []
    assert backtest_obj.min_days == 14


def test_backtesting_uses_given_prices(backtesting_module):
    company_obj = FakeCompany()
    given_df = FakeCompany(n_rows=100).get_historical_prices()
    backtest_obj = backtesting_module.BackTesting(
        company=company_obj, data_gateway=None, prices_df=given_df
    )
    assert backtest_obj.prices_analysis is given_df
    #: the longest window has to fit in the training sample (70%)
    assert backtest_obj.max_days == 70
    assert company_obj.price_call_list == []


@pytest.mark.parametrize(
    "n_rows,expected_max_days", [(1000, 260), (260, 182), (50, 35)]
)
def test_backtesting_lazy_download_once(backtesting_module, n_rows, expected_max_days):
    company_obj = FakeCompany(n_rows=n_rows)
    backtest_obj = backtesting_module.BackTesting(
        company=company_obj, data_gateway=None, period="10y", interval="1wk"
    )
    assert backtest_obj.max_days == expected_max_days
    first_df = backtest_obj.prices_analysis
    assert backtest_obj.prices_analysis is first_df
    assert len(first_df) == n_rows
    assert company_obj.price_call_list == [{"period": "10y", "interval": "1wk"}]


def test_compute_simulated_ev_skips_max_history(backtesting_module):
    company_obj = FakeCompany()
    backtest_obj = backtesting_module.BackTesting(
        company=company_obj, data_gateway=None
    )
    with pytest.raises(StopAfterPrices):
        backtest_obj.compute_simulated_ev(currency="EUR")
    assert company_obj.price_call_list == [{"period": "5y", "interval": "1wk"}]


def test_backtesting_methods_are_sync(backtesting_module):
    for method_name in (
        "compute_simulated_ev",
        "backtesting_rsi_mfi_strategy",
        "backtesting_distribution_ret_strategy",
        "backtesting_elliott_waves_strategy",
    ):
        method_obj = getattr(backtesting_module.BackTesting, method_name)
        assert not inspect.iscoroutinefunction(method_obj), method_name
        assert "batch_run" not in inspect.signature(method_obj).parameters


def test_adapter_requests_exact_yahoo_modules(monkeypatch):
    """get_info -> ``key_stats``, get_summary_profile -> ``summary_profile``."""
    real_fetch_module = gy._fetch_module
    request_list = []

    def spy_fetch_module(ticker, module):
        request_list.append((ticker, module))
        return real_fetch_module(ticker, module)

    monkeypatch.setattr(gy, "_fetch_module", spy_fetch_module)
    adapter_obj = gy.YahooQueryAdapter()
    adapter_obj.get_info("TST")
    assert request_list == [("TST", "key_stats")]
    assert [call_tuple[0] for call_tuple in YQ_CALL_LIST] == ["Ticker", "key_stats"]
    adapter_obj.get_summary_profile("TST")
    assert request_list == [("TST", "key_stats"), ("TST", "summary_profile")]
    assert [call_tuple[0] for call_tuple in YQ_CALL_LIST] == [
        "Ticker",
        "key_stats",
        "summary_profile",
    ]
