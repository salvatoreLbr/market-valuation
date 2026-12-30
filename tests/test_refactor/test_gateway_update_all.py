"""DBGateway.save_trades_list / get_latest_by_ticker and cmd_cli.update_* on
in-memory SQLite, with Yahoo replaced by synthetic data."""

import ast
import inspect
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

import market_valuation
from market_valuation import cmd_cli
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.gateway import DBGateway, Gateway
from market_valuation.db.main import get_db
from market_valuation.instrument import Frequency
from market_valuation.single_name.analysis_functions import TechnicalAnalysis
from market_valuation.single_name.elliot_waves import compute_elliott_waves
from market_valuation.single_name.utils import (
    compute_trades_and_performance,
    compute_trades_and_performance_distribution_analysis,
)

from .conftest import make_prices_df

TICKER = "TEST"
OLD_DATE = datetime(2026, 1, 5, 10, 0, 0)
LATEST_DATE = datetime(2026, 6, 5, 10, 0, 0)


def _read(model, **kwargs) -> pd.DataFrame:
    with get_db() as db_session:
        return get_table(db_session, model, **kwargs)


def _insert(model, info_list: list) -> None:
    with get_db() as db_session:
        assert create_table(db_session, model, info_list)[0]


def _trade_record_dict(trade_date: date, trade: str, price: float) -> dict:
    return {
        "ticker": TICKER,
        "shortName": "Test Co",
        "analysisDate": LATEST_DATE,
        "indicator": "RSI",
        "tradeDate": trade_date,
        "trade": trade,
        "tradePrice": price,
    }


#########################
#### Gateway ############
#########################
def test_gateway_declares_new_abstract_methods():
    abstract_set = Gateway.__abstractmethods__
    assert {"save_trades_list", "get_latest_by_ticker"} <= abstract_set


def test_save_trades_list(engine_obj):
    record_dict_list = [
        _trade_record_dict(date(2026, 1, 2), "buy", 10.0),
        _trade_record_dict(date(2026, 1, 9), "sell", 11.5),
    ]
    assert DBGateway().save_trades_list(record_dict_list) is True
    trades_df = _read(models.Trades, order_by_list=["id"])
    assert list(trades_df.trade) == ["buy", "sell"]
    assert list(trades_df.tradePrice) == [10.0, 11.5]
    #: empty list: nothing inserted, no error
    assert DBGateway().save_trades_list([]) is True
    assert _read(models.Trades).shape[0] == 2


def test_save_trades_list_raises_on_failure(engine_obj):
    bad_record_dict = {**_trade_record_dict(date(2026, 1, 2), "buy", 1.0), "x": 1}
    with pytest.raises(Exception, match="UnknownColumn"):
        DBGateway().save_trades_list([bad_record_dict])
    assert _read(models.Trades).empty


def _ret_dist_record_dict(ticker: str, analysis_date: datetime, buy_level: float):
    return {
        "ticker": ticker,
        "shortName": f"{ticker} Co",
        "analysisDate": analysis_date,
        "buyLevel": buy_level,
        "buyFrequency": "SETTIMANALE",
        "sellLevel": 0.5,
        "sellFrequency": "GIORNALIERA",
        "retStrategy": 0.1,
        "nTrades": 1,
        "suggestion": "buy",
        "lastTradeDate": date(2026, 1, 1),
        "lastTradePrice": 1.0,
    }


def test_get_latest_by_ticker(engine_obj):
    _insert(
        models.StocksSimulationRetDistribution,
        [
            _ret_dist_record_dict(TICKER, OLD_DATE, -1.0),
            _ret_dist_record_dict(TICKER, LATEST_DATE, -0.5),
            _ret_dist_record_dict("OTHER", datetime(2026, 12, 1), -2.0),
        ],
    )
    latest_df = DBGateway().get_latest_by_ticker(
        models.StocksSimulationRetDistribution, TICKER
    )
    assert latest_df.shape[0] == 1
    assert latest_df.iloc[0]["buyLevel"] == -0.5
    assert latest_df.iloc[0]["ticker"] == TICKER
    #: quote in the ticker is plain data; unknown ticker -> empty
    for ticker in ("NONE", "x' or 1==1 or '"):
        empty_df = DBGateway().get_latest_by_ticker(
            models.StocksSimulationRetDistribution, ticker
        )
        assert empty_df.empty


#########################
#### Keyword arguments ##
#########################
_SOURCE_DIR = Path(market_valuation.__file__).parent


def _save_strategy_call_list() -> list[tuple[str, int, str, int, list[str]]]:
    """Calls ``*.save_strategy_*(...)`` in the service modules with keywords."""
    call_list = []
    for relative_path in (
        "cmd_cli.py",
        "batch_backtest.py",
        "single_name/backtesting_strategy.py",
    ):
        tree_obj = ast.parse((_SOURCE_DIR / relative_path).read_text())
        for node_obj in ast.walk(tree_obj):
            if (
                isinstance(node_obj, ast.Call)
                and isinstance(node_obj.func, ast.Attribute)
                and node_obj.func.attr.startswith("save_strategy")
            ):
                call_list.append(
                    (
                        relative_path,
                        node_obj.lineno,
                        node_obj.func.attr,
                        len(node_obj.args),
                        [kw.arg for kw in node_obj.keywords],
                    )
                )
    return call_list


@pytest.mark.parametrize("gateway_class", [DBGateway, Gateway])
def test_save_strategy_calls_match_gateway_signatures(gateway_class):
    """Each call binds to the signature of both the abstract and the DB gateway
    (a wrong keyword raises TypeError only when the code path runs)."""
    call_list = _save_strategy_call_list()
    #: 3 updates in cmd_cli, 4 full backtests (the batch saves nothing itself)
    assert len(call_list) == 7
    mismatch_list = []
    for relative_path, lineno, method_name, arg_count, keyword_list in call_list:
        signature_obj = inspect.signature(getattr(gateway_class, method_name))
        try:
            signature_obj.bind("self", *range(arg_count), **dict.fromkeys(keyword_list))
        except TypeError as e:
            mismatch_list.append(f"{relative_path}:{lineno} {method_name}: {e}")
    assert mismatch_list == []


def test_gateway_abstract_methods_take_self():
    missing_list = [
        name
        for name in sorted(Gateway.__abstractmethods__)
        if next(iter(inspect.signature(getattr(Gateway, name)).parameters), None)
        != "self"
    ]
    assert missing_list == []


#########################
#### update_* / update_all
#########################
class _FakeCompany:
    def __init__(self, gateway=None, ticker=None, found=True, prices_df=None):
        self.ticker = ticker
        self.found = found
        self.prices_df = prices_df

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        if not self.found:
            return pd.DataFrame()
        return pd.DataFrame({"symbol": [TICKER], "shortname": ["Test Co"]})

    def get_historical_prices(self, *args, **kwargs) -> pd.DataFrame:
        return self.prices_df.copy()


RSI_MFI_PARAM_DICT = {
    "daysRSI": 14,
    "buyLevelRSI": 40,
    "sellLevelRSI": 60,
    "daysMFI": 14,
    "buyLevelMFI": 40,
    "sellLevelMFI": 60,
}
RET_PARAM_DICT = {
    "buyLevel": -0.5,
    "buyFrequency": "SETTIMANALE",
    "sellLevel": 0.5,
    "sellFrequency": "SETTIMANALE",
}
EW_PARAM_DICT = {
    "window_peak_through": 10,
    "percEndOfTargetWave2": 0.0,
    #: wave 3 / wave 5 thresholds unused since the Elliott fix: None
    "percEndOfTargetWave3": None,
    "percEndOfTargetWave4": 0.0,
    "percEndOfTargetWave5": None,
    "horizonDistribution": "daily",
}


def _seed_previous_analyses() -> None:
    _insert(models.Users, [{"id": 1, "name": "u", "email": "u@x.it"}])
    rsi_mfi_list = []
    for analysis_date, days in ((OLD_DATE, 20), (LATEST_DATE, 14)):
        rsi_mfi_list.append(
            {
                "userId": 1,
                "ticker": TICKER,
                "shortName": "Test Co",
                "analysisDate": analysis_date,
                **RSI_MFI_PARAM_DICT,
                "daysRSI": days,
            }
        )
    _insert(models.StocksSimulationRSIMFI, rsi_mfi_list)
    _insert(
        models.StocksSimulationRetDistribution,
        [
            {
                **_ret_dist_record_dict(TICKER, LATEST_DATE, 0.0),
                **RET_PARAM_DICT,
            }
        ],
    )
    _insert(
        models.StocksSimulationElliottWaves,
        [
            {
                "userId": 1,
                "ticker": TICKER,
                "shortName": "Test Co",
                "analysisDate": LATEST_DATE,
                **EW_PARAM_DICT,
            }
        ],
    )


@pytest.fixture
def update_env(engine_obj, monkeypatch, no_network):
    """SQLite with previous analyses, fake Yahoo, spy on save_trades_list."""
    prices_df = make_prices_df(500)
    _seed_previous_analyses()
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(
        cmd_cli,
        "Company",
        lambda gateway, ticker: _FakeCompany(ticker=ticker, prices_df=prices_df),
    )
    save_spy_obj = mock.Mock(wraps=DBGateway.save_trades_list)

    def _spy(self, record_dict_list):
        return save_spy_obj(self, record_dict_list)

    monkeypatch.setattr(DBGateway, "save_trades_list", _spy)
    return prices_df, save_spy_obj


def _indicator_list(save_spy_obj) -> list[set]:
    return [
        {record_dict["indicator"] for record_dict in call_obj.args[1]}
        for call_obj in save_spy_obj.call_args_list
    ]


def test_update_rsi_mfi_strategy(update_env):
    prices_df, save_spy_obj = update_env
    stock_info_df = DBGateway().get_latest_by_ticker(
        models.StocksSimulationRSIMFI, TICKER
    )
    cmd_cli.update_rsi_mfi_strategy(
        stock_info_df=stock_info_df,
        historic_prices_df=prices_df,
        user_id=1,
        ticker=TICKER,
        stock_name="Test Co",
    )
    rsi_obj = compute_trades_and_performance(
        prices_df, TechnicalAnalysis(prices_df).compute_rsi(14), 40, 60
    )
    mfi_obj = compute_trades_and_performance(
        prices_df, TechnicalAnalysis(prices_df).compute_mfi(14), 40, 60
    )
    assert save_spy_obj.call_count == 1
    trades_df = _read(models.Trades)
    assert (trades_df.indicator == "RSI").sum() == len(rsi_obj.trade_list)
    assert (trades_df.indicator == "MFI").sum() == len(mfi_obj.trade_list)
    assert _read(models.StocksSimulationRSIMFI).shape[0] == 3
    latest_df = DBGateway().get_latest_by_ticker(models.StocksSimulationRSIMFI, TICKER)
    assert latest_df.iloc[0]["maxStrategyRetRSI"] == pytest.approx(rsi_obj.ret_strategy)
    assert latest_df.iloc[0]["nTradeMFI"] == mfi_obj.n_trade


def test_update_ret_strategy(update_env):
    prices_df, save_spy_obj = update_env
    stock_ret_dist_df = DBGateway().get_latest_by_ticker(
        models.StocksSimulationRetDistribution, TICKER
    )
    cmd_cli.update_ret_strategy(
        stock_ret_dist_df=stock_ret_dist_df,
        historic_prices_df=prices_df,
        ticker=TICKER,
    )
    expected_obj = compute_trades_and_performance_distribution_analysis(
        prices_df,
        [(-0.5, Frequency.SETTIMANALE), (0.5, Frequency.SETTIMANALE)],
    )
    assert save_spy_obj.call_count == 1
    assert _read(models.Trades).shape[0] == len(expected_obj.trade_list)
    ret_df = _read(models.StocksSimulationRetDistribution)
    assert ret_df.shape[0] == 2
    assert (
        ret_df.sort_values("analysisDate").iloc[-1]["nTrades"] == expected_obj.n_trades
    )


def test_update_ew_strategy(update_env):
    prices_df, save_spy_obj = update_env
    ew_strategy_df = DBGateway().get_latest_by_ticker(
        models.StocksSimulationElliottWaves, TICKER
    )
    cmd_cli.update_ew_strategy(
        ew_strategy_df=ew_strategy_df,
        historic_prices_df=prices_df,
        user_id=1,
        ticker=TICKER,
        short_name="Test Co",
    )
    _, trade_list = compute_elliott_waves(TICKER, prices_df, [10, 0.0, 0.0, "daily"])
    assert save_spy_obj.call_count == 1
    assert len(trade_list) > 0
    assert _read(models.Trades).shape[0] == len(trade_list)
    ew_df = _read(models.StocksSimulationElliottWaves)
    assert ew_df.shape[0] == 2
    new_series = ew_df.sort_values("analysisDate").iloc[-1]
    assert new_series["percEndOfTargetWave3"] is None or pd.isna(
        new_series["percEndOfTargetWave3"]
    )
    assert new_series["percEndOfTargetWave5"] is None or pd.isna(
        new_series["percEndOfTargetWave5"]
    )
    assert new_series["percEndOfTargetWave2"] == 0.0
    assert new_series["percEndOfTargetWave4"] == 0.0
    assert new_series["nTradeEW"] == len(trade_list) // 2


def test_update_all_end_to_end(update_env):
    _, save_spy_obj = update_env
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    message_obj.assert_not_called()
    #: one save per strategy, no indicator saved twice
    assert _indicator_list(save_spy_obj) in (
        [{"RSI", "MFI"}, {"RET"}, {"EW"}],
        [{"RSI"}, {"RET"}, {"EW"}],
        [{"MFI"}, {"RET"}, {"EW"}],
    )
    trades_df = _read(models.Trades)
    duplicated_series = trades_df.duplicated(
        subset=["indicator", "analysisDate", "tradeDate", "trade"]
    )
    assert not duplicated_series.any()
    assert _read(models.StocksSimulationRSIMFI).shape[0] == 3
    assert _read(models.StocksSimulationRetDistribution).shape[0] == 2
    assert _read(models.StocksSimulationElliottWaves).shape[0] == 2


def test_update_all_no_yahoo_answer_goes_to_callback(
    engine_obj, monkeypatch, no_network
):
    _seed_previous_analyses()
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(
        cmd_cli, "Company", lambda gateway, ticker: _FakeCompany(found=False)
    )
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    message_obj.assert_called_once_with(
        f"Nessuna risposta ricevuta da Yahoo per il ticker: {TICKER}"
    )
    assert _read(models.Trades).empty
    assert _read(models.StocksSimulationRSIMFI).shape[0] == 2


def test_update_all_without_previous_analyses_messages_to_callback(
    engine_obj, monkeypatch, no_network, capsys
):
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(
        cmd_cli,
        "Company",
        lambda gateway, ticker: _FakeCompany(
            ticker=ticker, prices_df=make_prices_df(300)
        ),
    )
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    assert [call_obj.args[0] for call_obj in message_obj.call_args_list] == [
        f"- Nessuna informazione di backtesting RSI e MFI per {TICKER}",
        f"- Nessuna informazione di backtesting RET per {TICKER}",
        f"- Nessuna informazione di backtesting Elliott Waves per {TICKER}",
    ]
    assert "Nessuna informazione" not in capsys.readouterr().out
    assert _read(models.Trades).empty
