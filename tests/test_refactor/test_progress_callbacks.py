"""progress_updater and the forwarding of progress/message callbacks."""

from unittest import mock

import pandas as pd
import pytest

from market_valuation import cmd_cli
from market_valuation.db.gateway import Gateway
from market_valuation.progress import print_message, progress_updater
from market_valuation.single_name import backtesting_strategy as bts
from market_valuation.single_name import elliot_waves as ew
from market_valuation.single_name.analysis_functions import (
    parallel_computing_ret,
    parallel_computing_rsi_mfi,
)

from .conftest import make_prices_df


#########################
#### progress_updater ###
#########################
def _run(total: int, step_list: list[int]) -> list[float]:
    fraction_list: list[float] = []
    update = progress_updater(total, fraction_list.append)
    for step in step_list:
        update(step)
    return fraction_list


@pytest.mark.parametrize(
    ("total", "expected_calls"),
    [(1, 1), (7, 7), (100, 100), (250, 125), (1000, 100), (1280, 107), (4692, 102)],
)
def test_progress_updater_frequency_and_final(total, expected_calls):
    fraction_list = _run(total, [1] * total)
    every = max(1, total // 100)
    #: one call per multiple of ``every`` plus the final one if not a multiple
    assert len(fraction_list) == total // every + (1 if total % every else 0)
    assert len(fraction_list) == expected_calls
    assert fraction_list == sorted(fraction_list)
    assert all(0.0 < fraction <= 1.0 for fraction in fraction_list)
    assert fraction_list[-1] == 1.0
    assert fraction_list.count(1.0) == 1


def test_progress_updater_values_are_completed_fraction():
    fraction_list = _run(10, [1] * 10)
    assert fraction_list == pytest.approx([k / 10 for k in range(1, 11)])


def test_progress_updater_bigger_steps_and_overshoot():
    fraction_list = _run(10, [3, 3, 3, 3])
    assert fraction_list[-1] == 1.0  # capped at 1 even if n > total
    assert fraction_list == sorted(fraction_list)


def test_progress_updater_total_zero(capsys):
    #: empty grid: completion is reported at once, exactly once
    callback_obj = mock.Mock()
    progress_updater(0, callback_obj)
    callback_obj.assert_called_once_with(1.0)
    #: a stray update still reports 1.0 without dividing by 0
    callback_obj = mock.Mock()
    update = progress_updater(0, callback_obj)
    update()
    assert [c.args[0] for c in callback_obj.call_args_list] == [1.0, 1.0]
    #: without a callback nothing fails
    progress_updater(0)


def test_progress_updater_nonzero_total_no_immediate_call():
    callback_obj = mock.Mock()
    progress_updater(10, callback_obj)
    callback_obj.assert_not_called()


def test_progress_updater_without_callback():
    update = progress_updater(5)
    for _ in range(5):
        update()


def test_print_message(capsys):
    print_message("ciao")
    assert capsys.readouterr().out == "ciao\n"


#########################
#### Grid functions #####
#########################
def test_parallel_computing_rsi_mfi_forwards_progress():
    prices_df = make_prices_df(300)
    callback_obj = mock.Mock()
    grid_df = parallel_computing_rsi_mfi(
        indicator="rsi",
        min_buy_level=40,
        min_sell_level=70,
        prices=prices_df,
        days_list=[14, 17, 20],
        progress_callback=callback_obj,
    )
    assert not grid_df.empty
    fraction_list = [call_obj.args[0] for call_obj in callback_obj.call_args_list]
    assert fraction_list == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_parallel_computing_ret_forwards_progress():
    callback_obj = mock.Mock()
    parallel_computing_ret(
        2.0, 2.25, make_prices_df(400), progress_callback=callback_obj
    )
    fraction_list = [call_obj.args[0] for call_obj in callback_obj.call_args_list]
    assert fraction_list and fraction_list[-1] == 1.0
    assert fraction_list == sorted(fraction_list)


def test_parallel_compute_elliott_waves_forwards_progress():
    """Real (sequential, vectorized) grid: progress is reported once per
    window (25 threshold combinations each) and ends at 1.0."""
    callback_obj = mock.Mock()
    result_df = ew.parallel_compute_elliott_waves(
        "TEST", make_prices_df(200), progress_callback=callback_obj
    )
    assert len(result_df) == 125
    fraction_list = [call_obj.args[0] for call_obj in callback_obj.call_args_list]
    assert fraction_list
    assert fraction_list[-1] == 1.0
    assert fraction_list == sorted(fraction_list)
    assert all(0 < fraction <= 1 for fraction in fraction_list)
    assert len(fraction_list) == len(ew.ELLIOTT_PARAM_GRID_DICT["window_peak_through"])


#########################
#### BackTesting ########
#########################
class _FakeCompany:
    ticker = "TEST"

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        return pd.DataFrame({"symbol": ["TEST"], "shortname": ["Test Co"]})

    def get_historical_prices(self, *args, **kwargs):
        raise AssertionError("prices must come from prices_df")


@pytest.fixture
def no_get_db(monkeypatch):
    """BackTesting must save through the gateway only."""

    def _forbidden(*args, **kwargs):
        raise AssertionError("get_db used outside the gateway")

    import market_valuation.db.main as db_main

    monkeypatch.setattr(db_main, "get_db", _forbidden)
    for module_obj in (bts, cmd_cli):
        if hasattr(module_obj, "get_db"):
            monkeypatch.setattr(module_obj, "get_db", _forbidden)


def _backtesting(prices_df, **kwargs):
    #: autospec of the abstract Gateway: calls must match its declared signatures
    gateway_obj = mock.create_autospec(Gateway, instance=True)
    backtesting_obj = bts.BackTesting(
        company=_FakeCompany(), data_gateway=gateway_obj, prices_df=prices_df, **kwargs
    )
    return backtesting_obj, gateway_obj


def test_backtesting_rsi_mfi_callbacks_and_gateway(no_get_db, no_network):
    progress_obj, message_obj = mock.Mock(), mock.Mock()
    backtesting_obj, gateway_obj = _backtesting(
        make_prices_df(400),
        progress_callback=progress_obj,
        message_callback=message_obj,
    )
    result_dict = backtesting_obj.backtesting_rsi_mfi_strategy()
    message_list = [call_obj.args[0] for call_obj in message_obj.call_args_list]
    assert message_list == ["Backtesting RSI..", "Backtesting MFI.."]
    fraction_list = [call_obj.args[0] for call_obj in progress_obj.call_args_list]
    #: two grid searches (RSI then MFI), each ending at 1.0
    assert fraction_list.count(1.0) == 2
    gateway_obj.save_strategy_rsi_mfi_info.assert_called_once()
    gateway_obj.save_trades_list.assert_called_once()
    record_dict_list = gateway_obj.save_trades_list.call_args.args[0]
    indicator_set = {record_dict["indicator"] for record_dict in record_dict_list}
    assert indicator_set <= {"RSI", "MFI"}
    assert len(record_dict_list) == len(result_dict["trade_rsi_list"]) + len(
        result_dict["trade_mfi_list"]
    )
    assert all(record_dict["ticker"] == "TEST" for record_dict in record_dict_list)


def test_backtesting_ret_callbacks_and_gateway(no_get_db, no_network):
    progress_obj, message_obj = mock.Mock(), mock.Mock()
    backtesting_obj, gateway_obj = _backtesting(
        make_prices_df(400),
        progress_callback=progress_obj,
        message_callback=message_obj,
    )
    backtesting_obj.backtesting_distribution_ret_strategy()
    message_obj.assert_called_once_with("Backtesting returns distribution..")
    assert progress_obj.call_args_list[-1].args[0] == 1.0
    gateway_obj.save_trades_list.assert_called_once()
    gateway_obj.save_strategy_ret_dist.assert_called_once()
    record_dict_list = gateway_obj.save_trades_list.call_args.args[0]
    assert {record_dict["indicator"] for record_dict in record_dict_list} <= {"RET"}


def test_backtesting_elliott_forwards_callbacks(monkeypatch, no_get_db, no_network):
    received_dict = {}

    def _fake_grid(ticker, prices_df, progress_callback=None, cost_rate=None):
        received_dict["progress_callback"] = progress_callback
        return pd.DataFrame()

    monkeypatch.setattr(bts, "parallel_compute_elliott_waves", _fake_grid)
    progress_obj, message_obj = mock.Mock(), mock.Mock()
    backtesting_obj, gateway_obj = _backtesting(
        make_prices_df(100),
        progress_callback=progress_obj,
        message_callback=message_obj,
    )
    assert backtesting_obj.backtesting_elliott_waves_strategy() == {}
    assert received_dict["progress_callback"] is progress_obj
    message_obj.assert_called_once_with("No results from backtesting")
    gateway_obj.save_trades_list.assert_not_called()


def test_backtesting_default_message_callback_prints(capsys, monkeypatch):
    monkeypatch.setattr(
        bts, "parallel_compute_elliott_waves", lambda **kwargs: pd.DataFrame()
    )
    backtesting_obj, _ = _backtesting(make_prices_df(100))
    assert backtesting_obj.message_callback is print_message
    backtesting_obj.backtesting_elliott_waves_strategy()
    assert "No results from backtesting" in capsys.readouterr().out


#########################
#### cmd_cli ############
#########################
@pytest.fixture
def fake_cmd_cli_deps(monkeypatch):
    """Fake Yahoo adapter, Company and DB gateway in cmd_cli."""
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(cmd_cli, "Company", lambda gateway, ticker: _FakeCompany())
    monkeypatch.setattr(cmd_cli, "DBGateway", lambda: mock.Mock())


@pytest.mark.parametrize(
    ("function_name", "method_name", "error_prefix"),
    [
        ("backtesting_rsi_mfi", "backtesting_rsi_mfi_strategy", "Backtesting RSI-MFI"),
        ("backtesting_ret", "backtesting_distribution_ret_strategy", "Backtesting RET"),
        (
            "backtesting_elliott_waves",
            "backtesting_elliott_waves_strategy",
            "Backtesting of Elliott Waves",
        ),
    ],
)
def test_cmd_cli_errors_go_to_message_callback(
    monkeypatch, fake_cmd_cli_deps, function_name, method_name, error_prefix
):
    init_kwargs_dict = {}

    class _FailingBackTesting:
        def __init__(self, **kwargs):
            init_kwargs_dict.update(kwargs)

        def _fail(self):
            raise ValueError("boom-42")

    setattr(_FailingBackTesting, method_name, _FailingBackTesting._fail)
    monkeypatch.setattr(cmd_cli, "BackTesting", _FailingBackTesting)
    progress_obj, message_obj = mock.Mock(), mock.Mock()
    result_dict = getattr(cmd_cli, function_name)(
        ticker="TEST",
        prices_df=make_prices_df(50),
        progress_callback=progress_obj,
        message_callback=message_obj,
    )
    assert result_dict == {}
    assert init_kwargs_dict["progress_callback"] is progress_obj
    assert init_kwargs_dict["message_callback"] is message_obj
    message_obj.assert_called_once()
    text = message_obj.call_args.args[0]
    assert text.startswith(error_prefix) and "boom-42" in text


def test_cmd_cli_default_message_callback_prints(
    monkeypatch, fake_cmd_cli_deps, capsys
):
    class _FailingBackTesting:
        def __init__(self, **kwargs):
            pass

        def backtesting_distribution_ret_strategy(self):
            raise ValueError("boom-43")

    monkeypatch.setattr(cmd_cli, "BackTesting", _FailingBackTesting)
    assert cmd_cli.backtesting_ret(ticker="TEST", prices_df=make_prices_df(50)) == {}
    assert "boom-43" in capsys.readouterr().out
