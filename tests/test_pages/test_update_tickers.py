"""``update_tickers`` without a page: which service runs, errors, messages."""

from unittest import mock

import pytest
import streamlit as st

from market_valuation import cmd_cli

from .conftest import FakeCompany, read_table, seed_full, seed_ret


@pytest.fixture
def session_dict(pages_utils, monkeypatch) -> dict:
    session_dict = {"update_front_end_df": False}
    monkeypatch.setattr(st, "session_state", session_dict)
    monkeypatch.setattr(st, "progress", mock.Mock())
    return session_dict


def _ticker_list(mock_obj) -> list[str]:
    return [call_obj.kwargs["ticker"] for call_obj in mock_obj.call_args_list]


def test_saved_parameters_or_backtest(pages_utils, service_obj, session_dict):
    seed_full("AAA")
    seed_ret("^GSPC")
    pages_utils.update_tickers(["AAA", "NEW", "^GSPC"], 3)
    assert _ticker_list(service_obj.update_all) == ["AAA", "^GSPC"]
    assert _ticker_list(service_obj.backtest_all) == ["NEW"]
    assert [c.kwargs["fair_value"] for c in service_obj.update_all.call_args_list] == [
        True,
        False,
    ]
    for call_obj in (
        *service_obj.update_all.call_args_list,
        *service_obj.backtest_all.call_args_list,
    ):
        assert call_obj.kwargs["user_id"] == 3
    assert session_dict["update_front_end_df"] is True
    assert session_dict["update_message_list"] == []


def test_recompute(pages_utils, service_obj, session_dict):
    seed_full("AAA")
    pages_utils.update_tickers(["AAA", "NEW"], 3, recompute=True)
    assert _ticker_list(service_obj.backtest_all) == ["AAA", "NEW"]
    service_obj.update_all.assert_not_called()


@pytest.mark.parametrize("recompute", [False, True])
def test_error_does_not_stop_the_others(
    pages_utils, service_obj, session_dict, recompute
):
    for ticker in ("AAA", "BBB", "CCC"):
        seed_full(ticker)

    def _fail_on_b(ticker, **kwargs):
        if ticker == "BBB":
            raise RuntimeError("boom")
        return ({"ticker": ticker}, {"a": 1}, {"a": 1}, {"a": 1})

    called_obj = service_obj.backtest_all if recompute else service_obj.update_all
    called_obj.side_effect = _fail_on_b
    pages_utils.update_tickers(["AAA", "BBB", "CCC"], 1, recompute=recompute)
    assert _ticker_list(called_obj) == ["AAA", "BBB", "CCC"]
    assert session_dict["update_message_list"] == ["BBB: aggiornamento non riuscito"]
    assert session_dict["update_front_end_df"] is True


def test_failed_strategies_are_listed(pages_utils, service_obj, session_dict):
    service_obj.backtest_all.return_value = (
        {"strategyFromEV": "no-trade", "strategyFromPe": "no-trade"},
        {},
        {"a": 1},
        {},
    )
    pages_utils.update_tickers(["ETF", "^GSPC"], 1)
    assert session_dict["update_message_list"] == [
        "ETF: fair value non disponibile",
        "ETF: backtest RSI/MFI non riuscito",
        "ETF: backtest EW non riuscito",
        "^GSPC: backtest RSI/MFI non riuscito",
        "^GSPC: backtest EW non riuscito",
    ]


def test_real_services_with_fake_yahoo(pages_utils, session_dict, monkeypatch):
    """First analysis and update with the real services: only the fair value
    is missing (the fake has no balance sheet), and no traceback is shown."""
    monkeypatch.setattr(cmd_cli, "Company", FakeCompany)
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    pages_utils.update_tickers(["AAA"], 7)
    assert session_dict["update_message_list"] == ["AAA: fair value non disponibile"]
    assert cmd_cli.has_saved_backtest("AAA")
    pages_utils.update_tickers(["AAA"], 7)
    assert session_dict["update_message_list"] == []
    for model in (
        cmd_cli.StocksSimulationRSIMFI,
        cmd_cli.StocksSimulationElliottWaves,
    ):
        assert list(read_table(model)["userId"]) == [7, 7]
    assert len(read_table(cmd_cli.StocksSimulationRetDistribution)) == 2
    pages_utils.init_session_dataframes()
    assert list(session_dict["stock_analytics_df"]["Ticker"]) == ["AAA"]
