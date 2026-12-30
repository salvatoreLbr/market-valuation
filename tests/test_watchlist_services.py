"""Services of ``cmd_cli`` behind the favourites, on the temporary SQLite DB.

(``test_cmd_cli.py`` is entirely marked as integration.)
"""

from datetime import datetime

import pandas as pd
import pytest

from market_valuation import cmd_cli
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.main import get_db

SERVICE_LIST = [
    "compute_fair_value",
    "backtesting_rsi_mfi",
    "backtesting_ret",
    "backtesting_elliott_waves",
]


def _insert(model, row_dict_list: list[dict]) -> None:
    with get_db() as db_session:
        assert create_table(db_session, model, row_dict_list)[0]


def _watchlist_df() -> pd.DataFrame:
    with get_db() as db_session:
        return get_table(db_session, models.Watchlist, order_by_list=["id"])


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (models.StocksSimulationRSIMFI, True),
        (models.StocksSimulationRetDistribution, True),
        (models.StocksSimulationElliottWaves, True),
        (models.StocksSimulationEV, False),
    ],
)
def test_has_saved_backtest(model, expected):
    assert cmd_cli.has_saved_backtest("AAA") is False
    _insert(model, [{"ticker": "AAA", "analysisDate": datetime(2026, 1, 1)}])
    assert cmd_cli.has_saved_backtest("AAA") is expected
    assert cmd_cli.has_saved_backtest("AA") is False


@pytest.fixture
def lists():
    _insert(models.Users, [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])
    _insert(
        models.Lists,
        [
            {"id": 10, "userId": 1, "listName": "x"},
            {"id": 11, "userId": 1, "listName": "y"},
            {"id": 20, "userId": 2, "listName": "z"},
        ],
    )


def test_add_to_watchlist(lists):
    assert cmd_cli.add_to_watchlist(1, 10, "AAA", "Aaa") is True
    assert cmd_cli.add_to_watchlist(1, 10, "AAA", "Aaa") is False
    #: other list and other user are independent
    assert cmd_cli.add_to_watchlist(1, 11, "AAA", "Aaa") is True
    assert cmd_cli.add_to_watchlist(2, 20, "AAA", "Aaa") is True
    watchlist_df = _watchlist_df()
    row_list = watchlist_df[["userId", "listId", "ticker", "shortName"]].to_numpy()
    assert row_list.tolist() == [
        [1, 10, "AAA", "Aaa"],
        [1, 11, "AAA", "Aaa"],
        [2, 20, "AAA", "Aaa"],
    ]


@pytest.mark.parametrize("list_id", [20, 99])
def test_add_to_watchlist_rejects_lists_of_others(lists, list_id):
    with pytest.raises(ValueError, match=f"List {list_id} does not belong to user 1"):
        cmd_cli.add_to_watchlist(1, list_id, "AAA", "Aaa")
    assert _watchlist_df().empty


@pytest.mark.parametrize(
    ("kwargs_dict", "user_id", "period"),
    [({}, None, "max"), ({"user_id": 7, "period": "5y"}, 7, "5y")],
)
def test_backtest_all_passes_user_id(monkeypatch, kwargs_dict, user_id, period):
    prices_df = pd.DataFrame({"close": [1.0]})
    period_list = []

    class _FakeCompany:
        def __init__(self, gateway, ticker):
            pass

        def get_historical_prices(self, period):
            period_list.append(period)
            return prices_df

    call_dict = {}

    def _fake_service(name):
        def _service(**service_kwargs):
            call_dict[name] = service_kwargs
            return {"service": name}

        return _service

    monkeypatch.setattr(cmd_cli, "Company", _FakeCompany)
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    for name in SERVICE_LIST:
        monkeypatch.setattr(cmd_cli, name, _fake_service(name))
    result_tuple = cmd_cli.backtest_all("AAA", **kwargs_dict)
    assert [result_dict["service"] for result_dict in result_tuple] == SERVICE_LIST
    #: prices downloaded once and shared
    assert period_list == [period]
    for name in SERVICE_LIST:
        assert call_dict[name]["user_id"] == user_id
        assert call_dict[name]["ticker"] == "AAA"
        if name != "compute_fair_value":
            assert call_dict[name]["prices_df"] is prices_df
            assert call_dict[name]["period"] == period
