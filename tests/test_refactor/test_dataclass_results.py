"""Dataclass results (IndicatorPerformance, RetDistributionPerformance,
ElliottWavePerformance): field order, types and consistency with the numpy
kernels of ``backtest_engine``, on synthetic data.

The old comparison against the HEAD tuples (loaded via ``git show``) was
removed: HEAD now contains the dataclass versions.
"""

import dataclasses
import math
from datetime import date

import numpy as np
import pytest

from market_valuation.instrument import Frequency
from market_valuation.single_name import backtest_engine as be
from market_valuation.single_name import elliot_waves as ew
from market_valuation.single_name import utils as su
from market_valuation.single_name.analysis_functions import (
    TechnicalAnalysis,
    frequency_window,
)

from .conftest import make_prices_df


def _assert_trade_list_structure(trade_list: list) -> None:
    """(date, "buy"/"sell", float) tuples, alternating from a buy, by date."""
    assert isinstance(trade_list, list)
    for i, trade_tuple in enumerate(trade_list):
        assert isinstance(trade_tuple, tuple) and len(trade_tuple) == 3
        trade_date, operation, price = trade_tuple
        assert isinstance(trade_date, date)
        assert operation == ("buy" if i % 2 == 0 else "sell")
        assert isinstance(price, float) and price > 0
    date_list = [trade_tuple[0] for trade_tuple in trade_list]
    assert date_list == sorted(date_list)


#: Cost of each operation agreed for the project (0.1%)
COST = 0.001


def _expected_trade_stats(trade_list: list) -> tuple[list, list]:
    ret_list, days_list = [], []
    for buy_tuple, sell_tuple in zip(trade_list[0::2], trade_list[1::2]):
        ret_list.append(sell_tuple[2] * (1 - COST) / (buy_tuple[2] * (1 + COST)) - 1)
        days_list.append((sell_tuple[0] - buy_tuple[0]).days)
    return ret_list, days_list


#########################
#### IndicatorPerformance
#########################
INDICATOR_FIELD_LIST = [
    "trade_list",
    "n_trade",
    "last_value",
    "last_trade_date",
    "suggestion",
    "ret_list",
    "mean_ret",
    "days_list",
    "mean_days",
    "ret_strategy",
    "out_of_sample",
]


def test_indicator_performance_fields_in_old_order():
    assert [f.name for f in dataclasses.fields(su.IndicatorPerformance)] == (
        INDICATOR_FIELD_LIST
    )


@pytest.mark.parametrize(
    ("n", "indicator", "days", "buy_level", "sell_level"),
    [
        (800, "rsi", 14, 30, 70),
        (800, "rsi", 20, 40, 60),
        (800, "mfi", 14, 25, 75),
        (800, "rsi", 14, 60, 40),  # overlapping levels
        (800, "rsi", 14, -1, 101),  # no trades
    ],
)
def test_indicator_performance_matches_kernels(
    n, indicator, days, buy_level, sell_level
):
    prices_df = make_prices_df(n)
    analysis_obj = TechnicalAnalysis(prices_df)
    indicator_df = (
        analysis_obj.compute_rsi(days)
        if indicator == "rsi"
        else analysis_obj.compute_mfi(days)
    )
    perf_obj = su.compute_trades_and_performance(
        prices_df, indicator_df, buy_level, sell_level
    )
    assert isinstance(perf_obj, su.IndicatorPerformance)

    #: independent reconstruction with the numpy kernels
    col = indicator_df.columns[0]
    joined_df = prices_df.join(indicator_df).dropna().reset_index(drop=True)
    indicator_array = joined_df[col].to_numpy(float)
    high_array = joined_df.high.to_numpy(float)
    low_array = joined_df.low.to_numpy(float)
    is_buy_array, is_sell_array = be.threshold_signals(
        indicator_array, buy_level, sell_level
    )
    entry_array, exit_array = be.simulate_trades(is_buy_array, is_sell_array)
    ret_strategy, trade_ret_array = be.strategy_return(
        entry_array, exit_array, high_array, low_array, cost_rate=COST
    )

    _assert_trade_list_structure(perf_obj.trade_list)
    assert len(perf_obj.trade_list) == entry_array.size + exit_array.size
    assert [t[2] for t in perf_obj.trade_list[0::2]] == list(high_array[entry_array])
    assert [t[2] for t in perf_obj.trade_list[1::2]] == list(low_array[exit_array])
    assert [t[0] for t in perf_obj.trade_list[0::2]] == list(
        joined_df.date.iloc[entry_array]
    )

    assert type(perf_obj.n_trade) is int
    assert perf_obj.n_trade == exit_array.size == len(perf_obj.trade_list) // 2
    assert perf_obj.ret_strategy == pytest.approx(ret_strategy)
    assert perf_obj.ret_list == pytest.approx(list(trade_ret_array))
    expected_ret_list, expected_days_list = _expected_trade_stats(perf_obj.trade_list)
    assert perf_obj.ret_list == pytest.approx(expected_ret_list)
    assert perf_obj.days_list == expected_days_list
    assert all(isinstance(d, int) for d in perf_obj.days_list)
    assert perf_obj.mean_ret == pytest.approx(
        float(np.mean(expected_ret_list)) if expected_ret_list else 0
    )
    assert perf_obj.mean_days == pytest.approx(
        float(np.mean(expected_days_list)) if expected_days_list else 0
    )

    assert perf_obj.last_value == indicator_df.sort_index().iloc[-1, 0]
    in_position = bool(perf_obj.trade_list) and perf_obj.trade_list[-1][1] == "buy"
    if perf_obj.trade_list:
        assert perf_obj.last_trade_date == perf_obj.trade_list[-1][0]
    else:
        assert perf_obj.last_trade_date is None
        assert perf_obj.ret_strategy == 0.0
    assert perf_obj.suggestion in {"buy", "sell", "no trade"}
    if in_position:
        assert perf_obj.suggestion in {"buy", "sell"}
    else:
        assert perf_obj.suggestion in {"buy", "no trade"}


def test_indicator_performance_series_shorter_than_window():
    prices_df = make_prices_df(10)
    indicator_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    perf_obj = su.compute_trades_and_performance(prices_df, indicator_df, 30, 70)
    assert perf_obj.trade_list == []
    assert perf_obj.n_trade == 0
    assert perf_obj.last_trade_date is None
    assert perf_obj.suggestion == "no trade"
    assert perf_obj.ret_list == [] and perf_obj.days_list == []
    assert perf_obj.mean_ret == 0 and perf_obj.mean_days == 0
    #: empty sample: no trades, flat return; no indicator value yet
    assert perf_obj.ret_strategy == 0.0
    assert math.isnan(perf_obj.last_value)


#########################
#### RetDistributionPerformance
#########################
RET_FIELD_LIST = [
    "tech_indicator_df",
    "trade_list",
    "n_trades",
    "last_trade_type",
    "last_trade_date",
    "last_trade_price",
    "ret_list",
    "mean_ret",
    "days_list",
    "mean_days",
    "ret_strategy",
    "ret_buy_hold",
    "out_of_sample",
]


def test_ret_distribution_performance_fields_in_old_order():
    assert [f.name for f in dataclasses.fields(su.RetDistributionPerformance)] == (
        RET_FIELD_LIST
    )


def _zscore_array(close_array: np.ndarray, frequency: Frequency) -> np.ndarray:
    return be.expanding_zscore(
        be.period_returns(close_array, frequency_window(frequency))
    )


@pytest.mark.parametrize(
    "params_tuple",
    [
        (-1.25, Frequency.MENSILE, 2.75, Frequency.GIORNALIERA),
        (-0.5, Frequency.SETTIMANALE, 0.5, Frequency.SETTIMANALE),
        (1.0, Frequency.GIORNALIERA, -1.0, Frequency.MENSILE),
        (0.0, Frequency.MENSILE, 0.0, Frequency.SETTIMANALE),
        (-100.0, Frequency.MENSILE, 100.0, Frequency.MENSILE),  # no trades
    ],
)
def test_distribution_performance_matches_kernels(params_tuple):
    buy_level, freq_buy, sell_level, freq_sell = params_tuple
    prices_df = make_prices_df(900)
    perf_obj = su.compute_trades_and_performance_distribution_analysis(
        prices_df, [(buy_level, freq_buy), (sell_level, freq_sell)]
    )
    assert isinstance(perf_obj, su.RetDistributionPerformance)

    #: independent reconstruction with the numpy kernels
    close_array = prices_df.close.to_numpy(float)
    high_array = prices_df.high.to_numpy(float)
    low_array = prices_df.low.to_numpy(float)
    z_buy_array = _zscore_array(close_array, freq_buy)
    z_sell_array = _zscore_array(close_array, freq_sell)
    start = max(
        int(np.flatnonzero(~np.isnan(z_buy_array))[0]),
        int(np.flatnonzero(~np.isnan(z_sell_array))[0]),
    )
    with np.errstate(invalid="ignore"):
        #: signal on day t from z_{t-1}, from the second day of the sample on
        is_buy_array = z_buy_array[start:-1] < buy_level
        is_sell_array = z_sell_array[start:-1] > sell_level
    entry_array, exit_array = be.simulate_trades(is_buy_array, is_sell_array)
    entry_array, exit_array = entry_array + start + 1, exit_array + start + 1
    ret_strategy, trade_ret_array = be.strategy_return(
        entry_array, exit_array, high_array, low_array, cost_rate=COST
    )

    _assert_trade_list_structure(perf_obj.trade_list)
    assert len(perf_obj.trade_list) == entry_array.size + exit_array.size
    assert [t[2] for t in perf_obj.trade_list[0::2]] == list(high_array[entry_array])
    assert [t[2] for t in perf_obj.trade_list[1::2]] == list(low_array[exit_array])
    assert type(perf_obj.n_trades) is int
    assert perf_obj.n_trades == exit_array.size == len(perf_obj.trade_list) // 2
    assert perf_obj.ret_strategy == pytest.approx(ret_strategy)
    assert perf_obj.ret_list == pytest.approx(list(trade_ret_array))
    assert perf_obj.ret_buy_hold == pytest.approx(
        low_array[-1] / (high_array[start] * (1 + COST)) - 1
    )
    expected_ret_list, expected_days_list = _expected_trade_stats(perf_obj.trade_list)
    assert perf_obj.ret_list == pytest.approx(expected_ret_list)
    assert perf_obj.days_list == expected_days_list
    assert perf_obj.mean_ret == pytest.approx(
        float(np.mean(expected_ret_list)) if expected_ret_list else 0
    )
    assert perf_obj.mean_days == pytest.approx(
        float(np.mean(expected_days_list)) if expected_days_list else 0
    )

    if perf_obj.trade_list:
        last_date, last_type, last_price = perf_obj.trade_list[-1]
        assert perf_obj.last_trade_date == last_date
        assert perf_obj.last_trade_type == last_type
        assert perf_obj.last_trade_price == last_price
    else:
        assert perf_obj.n_trades == 0
        assert perf_obj.last_trade_date is None
        assert perf_obj.last_trade_type is None
        assert perf_obj.last_trade_price is None
        assert perf_obj.ret_strategy == 0.0

    detail_df = perf_obj.tech_indicator_df
    assert len(detail_df) == len(prices_df) - start
    assert {
        "date",
        "coeff_norm_buy",
        "coeff_norm_sell",
        "buy_level",
        "sell_level",
    } <= set(detail_df.columns)
    np.testing.assert_allclose(
        detail_df.coeff_norm_buy.to_numpy(float), z_buy_array[start:]
    )
    np.testing.assert_allclose(
        detail_df.coeff_norm_sell.to_numpy(float), z_sell_array[start:]
    )
    assert (detail_df.buy_level == buy_level).all()
    assert (detail_df.sell_level == sell_level).all()


#########################
#### ElliottWavePerformance
#########################
EW_FIELD_LIST = [
    "ret_buy_hold",
    "ret_strategy",
    "trade_list",
    "mean_days",
    "mean_ret",
    "last_trade_date",
    "n_trade",
    "suggestion",
]


def test_elliott_performance_fields_in_old_order():
    assert [f.name for f in dataclasses.fields(ew.ElliottWavePerformance)] == (
        EW_FIELD_LIST
    )


EW_CASE_LIST = [
    (600, 1, {}),
    (600, 2, {"window_peak_through": 10, "horizon_distribution": "daily"}),
    (
        800,
        3,
        {
            "window_peak_through": 20,
            "perc_end_of_target_wave_2": 0.4,
            "perc_end_of_target_wave_4": 0.2,
            "horizon_distribution": "daily",
        },
    ),
    (60, 4, {"window_peak_through": 30, "horizon_distribution": "daily"}),  # few waves
]


#: The Elliott model changed on purpose (no look-ahead, see
#: test_elliott_waves_vectorized.py): HEAD results are no longer expected to
#: match. Here: the dataclass is well formed and consistent with
#: compute_elliott_waves.
@pytest.mark.parametrize(("n", "seed", "kwargs_dict"), EW_CASE_LIST)
def test_elliott_compute_pl_dataclass(n, seed, kwargs_dict):
    prices_df = make_prices_df(n, seed=seed)
    perf_obj = ew.ElliottWavePredictor("TEST", prices_df.copy()).compute_pl(
        **kwargs_dict
    )
    assert isinstance(perf_obj, ew.ElliottWavePerformance)
    assert isinstance(perf_obj.ret_buy_hold, float)
    assert isinstance(perf_obj.ret_strategy, float)
    assert isinstance(perf_obj.trade_list, list)
    assert perf_obj.n_trade == len(perf_obj.trade_list) // 2
    assert perf_obj.suggestion in {"buy", "sell", "no trade"}
    if perf_obj.trade_list:
        assert perf_obj.last_trade_date == perf_obj.trade_list[-1][0]
        assert perf_obj.suggestion == perf_obj.trade_list[-1][1]
    else:
        assert perf_obj.last_trade_date is None
        assert perf_obj.suggestion == "no trade"
    assert perf_obj.ret_buy_hold == pytest.approx(
        prices_df["low"].iloc[-1] / (prices_df["high"].iloc[0] * (1 + COST)) - 1
    )


@pytest.mark.parametrize(("n", "seed", "kwargs_dict"), EW_CASE_LIST[1:3])
def test_compute_elliott_waves_matches_compute_pl(n, seed, kwargs_dict):
    prices_df = make_prices_df(n, seed=seed)
    combination_list = [
        kwargs_dict.get("window_peak_through", 5),
        kwargs_dict.get("perc_end_of_target_wave_2", 0.2),
        kwargs_dict.get("perc_end_of_target_wave_4", 0.0),
        kwargs_dict.get("horizon_distribution", "daily"),
    ]
    result_df, trade_list = ew.compute_elliott_waves(
        "TEST", prices_df.copy(), combination_list
    )
    perf_obj = ew.ElliottWavePredictor("TEST", prices_df.copy()).compute_pl(
        *combination_list
    )
    assert trade_list == perf_obj.trade_list
    row_series = result_df.iloc[0]
    assert row_series["ret_strategy"] == perf_obj.ret_strategy
    assert row_series["ret_buy_hold"] == perf_obj.ret_buy_hold
    assert row_series["n_trade"] == perf_obj.n_trade
    assert row_series["mean_ret_ew"] == perf_obj.mean_ret
    assert row_series["mean_days_ew"] == perf_obj.mean_days
    assert row_series["suggestion_ew"] == perf_obj.suggestion
