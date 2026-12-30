"""Shared fixtures of the page tests: temporary SQLite DB, fake Yahoo, no network.

The DB is the temporary one of ``tests/conftest.py``. The pages run with
``AppTest`` from ``app.py``, so ``pages`` is a top-level package as in Streamlit.
"""

import importlib
import socket
import sys
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from market_valuation.auth import authorization
from market_valuation.config import Config
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.main import get_db
from market_valuation.info_provider import get_info_yahoo
from tests.test_refactor.conftest import make_prices_df

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "market_valuation"
ANALYSIS_DATE = datetime(2026, 6, 5, 10, 30, 0)
PRICES_DF = make_prices_df(400)


def insert_rows(model, row_dict_list: list[dict]) -> None:
    with get_db() as db_session:
        assert create_table(db_session, model, row_dict_list) == (True, "ok")


def read_table(model, **kwargs) -> pd.DataFrame:
    with get_db() as db_session:
        return get_table(db_session, model, **kwargs)


def seed_ev(ticker: str, **override_dict) -> None:
    run_id = f"run{ticker}"
    insert_rows(
        models.StocksSimulationEV,
        [
            {
                "userId": 1,
                "idRunEv": run_id,
                "ticker": ticker,
                "shortName": f"{ticker} Co",
                "analysisDate": ANALYSIS_DATE,
                "lastPrice": 100.126,
                "priceFromComputedEV": 125.504,
                "strategyFromEV": "buy",
                "pe": 15.5,
                **override_dict,
            }
        ],
    )
    insert_rows(
        models.DataSimulationEV,
        [
            {
                "idRunEv": run_id,
                "ticker": ticker,
                "name": f"{ticker} Co",
                "year": year,
                "revenues": 100.0,
                "costs": 60.0,
                "ebit": 40.0,
                "ebitda": 45.0,
                "fcf": 30.0,
                "rocIncr": 0.1,
                "plowbackRatio": 0.5,
                "growthRate": 0.05,
                "wacc": 0.08,
            }
            for year in (2026, 2027)
        ],
    )


def seed_rsi_mfi(ticker: str, **override_dict) -> None:
    insert_rows(
        models.StocksSimulationRSIMFI,
        [
            {
                "userId": 1,
                "ticker": ticker,
                "shortName": f"{ticker} Co",
                "analysisDate": ANALYSIS_DATE,
                "retBuyHold": 0.5,
                "daysRSI": 14,
                "buyLevelRSI": 40,
                "sellLevelRSI": 60,
                "maxStrategyRetRSI": 0.12341,
                "suggestionRSI": "buy",
                "lastDateTradeRSI": date(2026, 5, 4),
                "nTradeRSI": 3,
                "meanRetRSI": 0.0411,
                "meanDaysRSI": 12,
                "daysMFI": 14,
                "buyLevelMFI": 40,
                "sellLevelMFI": 60,
                "maxStrategyRetMFI": -0.05,
                "suggestionMFI": "sell",
                "lastDateTradeMFI": date(2026, 5, 5),
                "nTradeMFI": 2,
                "meanRetMFI": -0.025,
                "meanDaysMFI": 9,
                **override_dict,
            }
        ],
    )


def seed_ret(ticker: str, **override_dict) -> None:
    insert_rows(
        models.StocksSimulationRetDistribution,
        [
            {
                "ticker": ticker,
                "shortName": f"{ticker} Co",
                "analysisDate": ANALYSIS_DATE,
                "buyLevel": -0.5,
                "buyFrequency": "SETTIMANALE",
                "sellLevel": 0.5,
                "sellFrequency": "SETTIMANALE",
                "retStrategy": 0.2,
                "nTrades": 4,
                "suggestion": "buy",
                "lastTradeDate": date(2026, 5, 6),
                "lastTradePrice": 10.504,
                **override_dict,
            }
        ],
    )


def seed_ew(ticker: str, **override_dict) -> None:
    insert_rows(
        models.StocksSimulationElliottWaves,
        [
            {
                "userId": 1,
                "ticker": ticker,
                "shortName": f"{ticker} Co",
                "analysisDate": ANALYSIS_DATE,
                "window_peak_through": 10,
                "percEndOfTargetWave2": 0.0,
                "percEndOfTargetWave4": 0.0,
                "horizonDistribution": "daily",
                "maxStrategyRetEW": 0.3,
                "suggestionEW": "sell",
                "lastDateTradeEW": date(2026, 5, 7),
                "nTradeEW": 1,
                "meanRetEW": 0.3,
                "meanDaysEW": 30.0,
                **override_dict,
            }
        ],
    )


def seed_trades(ticker: str, indicator_list=("RSI", "MFI", "RET", "EW")) -> None:
    """A buy and a last trade per strategy, dated as in the seeded analyses."""
    last_trade_dict = {
        "RSI": ("buy", date(2026, 5, 4), 10.5),
        "MFI": ("sell", date(2026, 5, 5), 20.126),
        "RET": ("buy", date(2026, 5, 6), 10.504),
        "EW": ("sell", date(2026, 5, 7), 30.0),
    }
    insert_rows(
        models.Trades,
        [
            {
                "ticker": ticker,
                "shortName": f"{ticker} Co",
                "analysisDate": ANALYSIS_DATE,
                "indicator": indicator,
                "tradeDate": trade_date,
                "trade": trade,
                "tradePrice": price,
            }
            for indicator in indicator_list
            for trade, trade_date, price in (
                ("buy", date(2026, 4, 1), 9.0),
                last_trade_dict[indicator],
            )
        ],
    )


def seed_full(ticker: str, fair_value: bool = True) -> None:
    if fair_value:
        seed_ev(ticker)
    seed_rsi_mfi(ticker)
    seed_ret(ticker)
    seed_ew(ticker)
    seed_trades(ticker)


def seed_user(user_id: int, email: str, password: str = "Secret123") -> None:
    insert_rows(
        models.Users,
        [
            {
                "id": user_id,
                "name": f"User{user_id}",
                "email": email,
                "password": authorization.get_hash(password),
                "role": "user",
            }
        ],
    )


def button_label_list(app_obj: AppTest) -> list[str]:
    return [button_obj.label for button_obj in app_obj.button]


def click(app_obj: AppTest, label: str) -> AppTest:
    """Click the only button with ``label``."""
    button_list = [b for b in app_obj.button if b.label == label]
    assert len(button_list) == 1, (label, button_label_list(app_obj))
    return button_list[0].click().run()


def fill(app_obj: AppTest, value_dict: dict[str, str]) -> None:
    for label, value in value_dict.items():
        input_list = [t for t in app_obj.text_input if t.label == label]
        assert len(input_list) == 1, label
        input_list[0].input(value)


def page_text(app_obj: AppTest) -> str:
    """Everything a user can read, joined."""
    return "\n".join(
        str(element_obj.value)
        for kind in (
            "header",
            "subheader",
            "markdown",
            "text",
            "warning",
            "info",
            "success",
            "error",
        )
        for element_obj in getattr(app_obj, kind)
    )


class FakeCompany:
    """``Company`` without Yahoo: fixed prices, one search result per symbol."""

    search_df = pd.DataFrame(
        {"symbol": ["NEW.MI", "AAA"], "shortname": ["New Spa", "AAA Co"]}
    )

    def __init__(self, gateway=None, ticker=None) -> None:
        self.ticker = ticker

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        return self.search_df.copy()

    def get_historical_prices(self, *args, **kwargs) -> pd.DataFrame:
        return PRICES_DF.copy()


def _drop_pages_modules() -> None:
    for name in [n for n in sys.modules if n.split(".")[0] == "pages"]:
        del sys.modules[name]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No sockets, no Yahoo, no secrets; bcrypt with few rounds."""

    def _blocked(*args, **kwargs):
        raise AssertionError("network access attempted in a unit test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    for name in ("_fetch_history", "_ticker_obj", "_search_quotes"):
        monkeypatch.setattr(get_info_yahoo, name, _blocked)
    monkeypatch.setattr("market_valuation.company.Company", FakeCompany)
    monkeypatch.setattr(authorization, "get_config", lambda: Config(ROUNDS="4"))
    authorization._bcrypt_rounds.cache_clear()
    yield
    authorization._bcrypt_rounds.cache_clear()


@pytest.fixture
def pages_utils(monkeypatch):
    """``pages.utils`` imported as Streamlit does, removed afterwards."""
    monkeypatch.syspath_prepend(str(APP_PATH))
    _drop_pages_modules()
    yield importlib.import_module("pages.utils")
    _drop_pages_modules()


@pytest.fixture
def service_obj(pages_utils, monkeypatch) -> mock.Mock:
    """``update_all``/``backtest_all`` used by the pages, replaced by mocks."""
    service_obj = mock.Mock()
    service_obj.backtest_all.return_value = (
        {"ticker": "x"},
        {"a": 1},
        {"a": 1},
        {"a": 1},
    )
    monkeypatch.setattr(pages_utils, "update_all", service_obj.update_all)
    monkeypatch.setattr(pages_utils, "backtest_all", service_obj.backtest_all)
    return service_obj


@pytest.fixture
def open_page(service_obj):
    """Open a page as a guest (``user_id=None``) or as a logged-in user."""

    def _open(page: str, user_id: int | None = None, **state_dict) -> AppTest:
        app_obj = AppTest.from_file(str(APP_PATH / "app.py"), default_timeout=30)
        app_obj.session_state["role"] = "user" if user_id else None
        app_obj.session_state["user_id"] = user_id
        app_obj.session_state["user_name"] = f"User{user_id}" if user_id else None
        for key, value in state_dict.items():
            app_obj.session_state[key] = value
        app_obj.run()
        assert not app_obj.exception
        return app_obj.switch_page(f"pages/{page}.py").run()

    return _open
