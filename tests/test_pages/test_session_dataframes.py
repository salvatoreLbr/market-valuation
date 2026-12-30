"""``init_session_dataframes``: any mix of saved analyses, and the formats shown.

The expected values of the full row are those of the previous implementation.
"""

import sys
from datetime import date, datetime

import pandas as pd
import pytest
import streamlit as st

from market_valuation.db import models

from .conftest import (
    insert_rows,
    seed_ev,
    seed_ew,
    seed_full,
    seed_ret,
    seed_rsi_mfi,
    seed_trades,
)

DATAFRAME_NAME_SET = {
    "equity_index_full_df",
    "equity_index_df",
    "stock_analytics_df",
    "trades_df",
    "data_simulation_ev_df",
}
FULL_ROW_DICT = {
    "Ticker": "AAA",
    "Società": "AAA Co",
    "Rendimento Buy&Hold": "50.0%",
    "Data analisi EV": "2026-06-05",
    "Prezzo di mercato": 100.13,
    "Prezzo Fair Value": 125.5,
    "Suggerimento Fair Value": "buy",
    "Rendimento potenziale": "25.34%",
    "Price/Earnings": 15.5,
    "Data analisi RET": date(2026, 6, 5),
    "Data ultimo trade RET": date(2026, 5, 6),
    "Suggerimento RET": "buy a 10.5",
    "Rendimento strategia RET": "20.0%",
    "# Trade RET": 4,
    "Data analisi RSI/MFI": date(2026, 6, 5),
    "Data ultimo trade MFI": date(2026, 5, 5),
    "Suggerimento MFI": "sell a 20.13",
    "Rendimento strategia MFI": "-5.0%",
    "# Trade MFI": 2,
    "Rendimento medio trade MFI": "-2.5%",
    "Gg medi per trade MFI": 9,
    "Data ultimo trade RSI": date(2026, 5, 4),
    "Suggerimento RSI": "buy a 10.5",
    "Rendimento strategia RSI": "12.34%",
    "# Trade RSI": 3,
    "Rendimento medio trade RSI": "4.11%",
    "Gg medi per trade RSI": 12,
    "Data analisi EW": date(2026, 6, 5),
    "Data ultimo trade EW": date(2026, 5, 7),
    "Suggerimento EW": "sell a 30.0",
    "Rendimento strategia EW": "30.0%",
    "# Trade EW": 1,
    "Rendimento medio trade EW": "30.0%",
}


@pytest.fixture
def load(pages_utils, monkeypatch):
    """Run ``init_session_dataframes`` on a plain dict session."""

    def _load() -> dict:
        session_dict = {}
        monkeypatch.setattr(st, "session_state", session_dict)
        pages_utils.init_session_dataframes()
        assert session_dict["update_front_end_df"] is False
        assert set(session_dict) >= DATAFRAME_NAME_SET
        return session_dict

    return _load


def _row(session_dict: dict, ticker: str) -> pd.Series:
    analytics_df = session_dict["stock_analytics_df"]
    row_df = analytics_df.loc[analytics_df["Ticker"] == ticker]
    assert len(row_df) == 1
    return row_df.iloc[0]


def test_empty_db_has_the_same_columns(load):
    empty_dict = load()
    assert all(empty_dict[name].empty for name in DATAFRAME_NAME_SET)
    seed_full("AAA")
    seed_full("^GSPC", fair_value=False)
    full_dict = load()
    for name in DATAFRAME_NAME_SET:
        assert set(empty_dict[name].columns) == set(full_dict[name].columns), name


@pytest.mark.parametrize("with_partial_rows", [False, True])
def test_full_row_formats(load, with_partial_rows):
    """The formats don't depend on the missing values of the other tickers."""
    seed_full("AAA")
    if with_partial_rows:
        seed_full("^GSPC", fair_value=False)
        seed_ev("ONLYEV")
        seed_ew("ONLYEW", lastDateTradeEW=None, nTradeEW=None, meanRetEW=None)
    session_dict = load()
    row_series = _row(session_dict, "AAA")
    assert {key: row_series[key] for key in FULL_ROW_DICT} == FULL_ROW_DICT
    assert isinstance(row_series["Data analisi EV"], str)
    assert set(session_dict["data_simulation_ev_df"]["ticker"]) == (
        {"AAA", "ONLYEV"} if with_partial_rows else {"AAA"}
    )


def test_latest_analysis_is_shown(load):
    seed_full("AAA")
    seed_ev(
        "AAA", idRunEv="old", analysisDate=datetime(2025, 1, 1), priceFromComputedEV=1.0
    )
    session_dict = load()
    assert _row(session_dict, "AAA")["Prezzo Fair Value"] == 125.5
    assert set(session_dict["data_simulation_ev_df"]["idRunEv"]) == {"runAAA"}


@pytest.mark.parametrize("ticker", ["ETF.MI", "^GSPC"])
def test_technical_strategies_without_fair_value(load, ticker):
    seed_full(ticker, fair_value=False)
    session_dict = load()
    row_series = _row(session_dict, ticker)
    fair_value_key_set = {
        "Data analisi EV",
        "Prezzo di mercato",
        "Prezzo Fair Value",
        "Suggerimento Fair Value",
        "Rendimento potenziale",
        "Price/Earnings",
    }
    assert all(pd.isna(row_series[key]) for key in fair_value_key_set)
    for key in set(FULL_ROW_DICT) - fair_value_key_set - {"Ticker", "Società"}:
        assert row_series[key] == FULL_ROW_DICT[key], key
    assert row_series["Società"] == f"{ticker} Co"
    index_df = session_dict["equity_index_df"]
    assert list(index_df["ticker"]) == (["^GSPC"] if ticker == "^GSPC" else [])
    if ticker == "^GSPC":
        assert index_df.iloc[0]["Data analisi RET"] == "2026-06-05"
        assert index_df.iloc[0]["Suggerimento RET"] == "buy"


@pytest.mark.parametrize("seed_function", [seed_rsi_mfi, seed_ret, seed_ew])
@pytest.mark.parametrize("ticker", ["ETF.MI", "^GSPC"])
def test_one_technical_strategy_only(load, seed_function, ticker):
    seed_function(ticker)
    row_series = _row(load(), ticker)
    assert row_series["Società"] == f"{ticker} Co"


def test_fair_value_only(load):
    seed_ev("AAA")
    row_series = _row(load(), "AAA")
    assert row_series["Rendimento potenziale"] == "25.34%"
    for indicator in ("RSI", "MFI", "RET", "EW"):
        assert pd.isna(row_series[f"Suggerimento {indicator}"])
        assert pd.isna(row_series[f"Rendimento strategia {indicator}"])
        assert row_series[f"# Trade {indicator}"] == 0


def test_strategy_without_trades(load):
    seed_ev("AAA")
    seed_ew(
        "AAA",
        maxStrategyRetEW=0.0,
        suggestionEW=None,
        lastDateTradeEW=None,
        nTradeEW=0,
        meanRetEW=0.0,
    )
    seed_rsi_mfi("AAA")
    seed_trades("AAA", indicator_list=["RSI"])
    row_series = _row(load(), "AAA")
    assert pd.isna(row_series["Suggerimento EW"])
    assert row_series["Rendimento strategia EW"] == "0.0%"
    assert row_series["# Trade EW"] == 0
    assert row_series["Suggerimento RSI"] == "buy a 10.5"
    assert {"trade_EW", "tradeDate_EW", "tradePrice_EW"} <= set(row_series.index)


def test_null_values(load):
    """Only the ticker is set in every table."""
    ticker_dict = {"ticker": "AAA", "analysisDate": datetime(2026, 6, 5)}
    for model in (
        models.StocksSimulationEV,
        models.StocksSimulationRSIMFI,
        models.StocksSimulationRetDistribution,
        models.StocksSimulationElliottWaves,
    ):
        insert_rows(model, [ticker_dict])
    row_series = _row(load(), "AAA")
    assert row_series["Data analisi EV"] == "2026-06-05"
    assert pd.isna(row_series["Prezzo Fair Value"])
    assert pd.isna(row_series["Rendimento potenziale"])
    assert "nan%" not in row_series.to_list()


@pytest.mark.parametrize("last_price", [None, 0.0])
def test_potential_return_without_market_price(load, last_price):
    seed_ev("AAA", lastPrice=last_price)
    assert pd.isna(_row(load(), "AAA")["Rendimento potenziale"])


@pytest.mark.parametrize("with_other_ticker", [True, False])
def test_trade_without_price(load, with_other_ticker):
    if with_other_ticker:
        seed_full("AAA")
    else:
        seed_ev("AAA")
    insert_rows(
        models.Trades,
        [
            {
                "ticker": "BBB",
                "analysisDate": datetime(2026, 6, 5),
                "indicator": "RSI",
                "tradeDate": date(2026, 5, 4),
                "trade": "buy",
                "tradePrice": None,
            }
        ],
    )
    signal = _row(load(), "AAA")["Suggerimento RSI"]
    assert signal == "buy a 10.5" if with_other_ticker else pd.isna(signal)


def test_tables_reloaded_only_on_request(pages_utils, monkeypatch):
    session_dict = {"update_front_end_df": False}
    monkeypatch.setattr(st, "session_state", session_dict)
    pages_utils.init_session_dataframes()
    assert session_dict == {"update_front_end_df": False}


@pytest.mark.parametrize(
    ("value", "color"),
    [
        ("buy a 10.5", "green"),
        ("sell a 3.0", "red"),
        (None, "grey"),
        (float("nan"), "grey"),
    ],
)
def test_color_survived(pages_utils, value, color):
    assert pages_utils.color_survived(value) == f"background-color: {color}"


def test_pages_package_is_the_app_one(pages_utils):
    assert sys.modules["pages.utils"] is pages_utils
