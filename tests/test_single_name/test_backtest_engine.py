"""Backtest kernels and wrappers vs explicit-loop references written from theory.

No network, no DB: all data is synthetic.
"""

import ast
import importlib
import inspect
import itertools
import math
import statistics
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import sqlalchemy
import streamlit as st

import market_valuation
from market_valuation.instrument import Frequency
from market_valuation.single_name import backtest_engine as be
from market_valuation.single_name import elliot_waves as ew
from market_valuation.single_name.analysis_functions import (
    PLStrategy,
    RetDistributionBacktest,
    TechnicalAnalysis,
    compute_ret,
    compute_rsi_mfi,
    parallel_computing_ret,
    parallel_computing_rsi_mfi,
)
from market_valuation.single_name.utils import (
    compute_trades_and_performance,
    compute_trades_and_performance_distribution_analysis,
)


#########################
#### Synthetic data #####
#########################
def make_prices_df(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    rng_obj = np.random.default_rng(seed)
    close_array = 100 * np.exp(np.cumsum(rng_obj.normal(0.0002, 0.015, n)))
    if n > 200:
        close_array[200] = close_array[199]  # flat close-to-close day
    open_array = close_array * (1 + rng_obj.normal(0, 0.003, n))
    high_array = np.maximum(open_array, close_array) * (
        1 + np.abs(rng_obj.normal(0, 0.006, n))
    )
    low_array = np.minimum(open_array, close_array) * (
        1 - np.abs(rng_obj.normal(0, 0.006, n))
    )
    # same typical price as the previous day -> neutral money flow
    if n > 300:
        high_array[300], low_array[300], close_array[300] = (
            high_array[299],
            low_array[299],
            close_array[299],
        )
    volume_array = rng_obj.integers(1_000, 1_000_000, n).astype(float)
    date_list = [date(2010, 1, 1) + timedelta(days=i) for i in range(n)]
    return pd.DataFrame(
        {
            "symbol": "TEST",
            "date": date_list,
            "open": open_array,
            "high": high_array,
            "low": low_array,
            "close": close_array,
            "volume": volume_array,
        }
    )


@pytest.fixture(scope="module")
def prices_df() -> pd.DataFrame:
    return make_prices_df()


#########################
#### References #########
#########################
#: Cost of each operation agreed for the project (0.1%)
COST = 0.001


def ref_index(up: float, down: float) -> float:
    """100 - 100/(1+up/down); 100 if down == 0, 50 if up == down == 0."""
    if down == 0:
        return 50.0 if up == 0 else 100.0
    return 100.0 - 100.0 / (1.0 + up / down)


def ref_rsi(close_list: list, n: int, method: str = "wilder") -> list:
    size = len(close_list)
    out_list = [math.nan] * size
    if size <= n:
        return out_list
    gain_list = [max(close_list[i] - close_list[i - 1], 0.0) for i in range(1, size)]
    loss_list = [max(close_list[i - 1] - close_list[i], 0.0) for i in range(1, size)]
    if method == "wilder":
        avg_gain = sum(gain_list[:n]) / n
        avg_loss = sum(loss_list[:n]) / n
        out_list[n] = ref_index(avg_gain, avg_loss)
        for t in range(n + 1, size):
            avg_gain = ((n - 1) * avg_gain + gain_list[t - 1]) / n
            avg_loss = ((n - 1) * avg_loss + loss_list[t - 1]) / n
            out_list[t] = ref_index(avg_gain, avg_loss)
    else:
        for t in range(n, size):
            avg_gain = sum(gain_list[t - n : t]) / n
            avg_loss = sum(loss_list[t - n : t]) / n
            out_list[t] = ref_index(avg_gain, avg_loss)
    return out_list


def ref_mfi(
    high_list: list, low_list: list, close_list: list, volume_list: list, n: int
) -> list:
    size = len(close_list)
    tp_list = [(high_list[i] + low_list[i] + close_list[i]) / 3 for i in range(size)]
    out_list = [math.nan] * size
    for t in range(n, size):
        pos_flow = neg_flow = 0.0
        for i in range(t - n + 1, t + 1):
            if tp_list[i] > tp_list[i - 1]:
                pos_flow += tp_list[i] * volume_list[i]
            elif tp_list[i] < tp_list[i - 1]:
                neg_flow += tp_list[i] * volume_list[i]
        out_list[t] = ref_index(pos_flow, neg_flow)
    return out_list


def ref_window(frequency: Frequency) -> int:
    return max(1, round(252 / frequency.value))


def ref_period_returns(close_list: list, window: int) -> list:
    out_list = [math.nan] * len(close_list)
    for t in range(window, len(close_list)):
        out_list[t] = close_list[t] / close_list[t - window] - 1
    return out_list


def ref_zscore(value_list: list) -> list:
    out_list = [math.nan] * len(value_list)
    for t, value in enumerate(value_list):
        past_list = [x for x in value_list[:t] if not math.isnan(x)]
        if math.isnan(value) or len(past_list) < 2:
            continue
        std = statistics.stdev(past_list)
        mean = statistics.fmean(past_list)
        out_list[t] = (value - mean) / std if std > 0 else math.nan
    return out_list


def ref_simulate(is_buy_list: list, is_sell_list: list) -> tuple:
    """Long-only single-position state machine, explicit loop."""
    entry_list, exit_list, in_position = [], [], False
    for t, (is_buy, is_sell) in enumerate(zip(is_buy_list, is_sell_list)):
        if is_buy and is_sell:
            continue
        if is_buy and not in_position:
            entry_list.append(t)
            in_position = True
        elif is_sell and in_position:
            exit_list.append(t)
            in_position = False
    return entry_list, exit_list


def ref_strategy_return(
    entry_list: list,
    exit_list: list,
    high_list: list,
    low_list: list,
    mark_to_market: bool = True,
    cost: float = COST,
) -> float:
    """Cash account: every operation leaves ``cost`` of its value to the broker."""
    cash = 1.0
    for k, exit_index in enumerate(exit_list):
        share_count = cash / (high_list[entry_list[k]] * (1 + cost))
        proceeds = share_count * low_list[exit_index]
        cash = proceeds - cost * proceeds
    if mark_to_market and len(entry_list) > len(exit_list):
        cash = cash / (high_list[entry_list[-1]] * (1 + cost)) * low_list[-1]
    return cash - 1


def ref_threshold_backtest(
    indicator_list: list,
    high_list: list,
    low_list: list,
    buy_level: float,
    sell_level: float,
    mark_to_market: bool = True,
    cost: float = COST,
) -> tuple:
    is_buy_list, is_sell_list = [False], [False]
    for t in range(1, len(indicator_list)):
        prev = indicator_list[t - 1]  # NaN comparisons are False
        is_buy_list.append(prev < buy_level)
        is_sell_list.append(prev > sell_level)
    entry_list, exit_list = ref_simulate(is_buy_list, is_sell_list)
    ret = ref_strategy_return(
        entry_list, exit_list, high_list, low_list, mark_to_market, cost
    )
    return ret, entry_list, exit_list


def ref_trade_list(entry_list, exit_list, date_list, high_list, low_list) -> list:
    op_list = [(i, "buy", high_list[i]) for i in entry_list]
    op_list += [(i, "sell", low_list[i]) for i in exit_list]
    op_list.sort()
    return [(date_list[i], op, price) for i, op, price in op_list]


def ref_ret_strategy(prices_df, buy_level, freq_buy, sell_level, freq_sell) -> dict:
    """Returns-distribution strategy from theory, explicit loops."""
    clean_df = prices_df.dropna(subset=["high", "low", "close"]).reset_index(drop=True)
    close_list = clean_df.close.tolist()
    high_list, low_list = clean_df.high.tolist(), clean_df.low.tolist()
    zbuy_list = ref_zscore(ref_period_returns(close_list, ref_window(freq_buy)))
    zsell_list = ref_zscore(ref_period_returns(close_list, ref_window(freq_sell)))
    start = next(
        t
        for t in range(len(close_list))
        if not math.isnan(zbuy_list[t]) and not math.isnan(zsell_list[t])
    )
    is_buy_list = [False] * len(close_list)
    is_sell_list = [False] * len(close_list)
    for t in range(start + 1, len(close_list)):
        is_buy_list[t] = zbuy_list[t - 1] < buy_level
        is_sell_list[t] = zsell_list[t - 1] > sell_level
    entry_list, exit_list = ref_simulate(is_buy_list, is_sell_list)
    return {
        "start": start,
        "zbuy_list": zbuy_list,
        "zsell_list": zsell_list,
        "ret_strategy": ref_strategy_return(entry_list, exit_list, high_list, low_list),
        "ret_buy_hold": low_list[-1] / (high_list[start] * (1 + COST)) - 1,
        "trade_list": ref_trade_list(
            entry_list, exit_list, clean_df.date.tolist(), high_list, low_list
        ),
    }


def assert_nan_allclose(actual_array, expected_list, rtol=1e-9, atol=1e-9):
    np.testing.assert_allclose(
        np.asarray(actual_array, float),
        np.asarray(expected_list, float),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )


#########################
#### Frequency ##########
#########################
def test_frequency_values_are_periods_per_year():
    assert Frequency.ANNUALE.value == 1
    assert Frequency.TRIMESTRALE.value == 4
    assert Frequency.MENSILE.value == 12
    assert Frequency.SETTIMANALE.value == 52
    assert Frequency.GIORNALIERA.value == 252


#########################
#### RSI ################
#########################
@pytest.mark.parametrize("method", ["wilder", "sma"])
@pytest.mark.parametrize("n", [1, 2, 14, 62, 260])
def test_rsi_matches_reference(prices_df, n, method):
    close_list = prices_df.close.tolist()
    assert_nan_allclose(
        be.rsi(np.array(close_list), n, method), ref_rsi(close_list, n, method)
    )


def test_rsi_hand_computed():
    close_array = np.array([1.0, 2.0, 1.0, 2.0, 3.0])
    # deltas +1, -1, +1, +1
    assert_nan_allclose(be.rsi(close_array, 2), [np.nan, np.nan, 50.0, 75.0, 87.5])
    assert_nan_allclose(
        be.rsi(close_array, 2, "sma"), [np.nan, np.nan, 50.0, 50.0, 100.0]
    )


def test_rsi_edge_cases():
    up_array = np.arange(1, 50, dtype=float)
    assert np.all(be.rsi(up_array, 14)[14:] == 100)
    assert np.all(be.rsi(up_array[::-1], 14)[14:] == 0)
    flat_array = np.ones(30)
    assert np.all(be.rsi(flat_array, 14)[14:] == 50)
    assert np.all(be.rsi(flat_array, 14, "sma")[14:] == 50)
    # first n values NaN, output aligned with input
    rsi_array = be.rsi(up_array, 14)
    assert rsi_array.shape == up_array.shape and np.isnan(rsi_array[:14]).all()
    # shorter than or equal to n -> all NaN
    assert np.isnan(be.rsi(up_array[:10], 14)).all()
    assert np.isnan(be.rsi(up_array[:14], 14)).all()
    assert be.rsi(np.array([]), 14).size == 0
    # sma: flat after a movement goes back to 50 once the window is flat
    mixed_array = np.array([1.0, 2.0, 2.0, 2.0, 2.0])
    assert be.rsi(mixed_array, 2, "sma")[4] == 50.0


#########################
#### MFI ################
#########################
@pytest.mark.parametrize("n", [1, 3, 14, 100])
def test_mfi_matches_reference(prices_df, n):
    col_list = [prices_df[k].tolist() for k in ("high", "low", "close", "volume")]
    actual_array = be.mfi(*[np.array(x_list) for x_list in col_list], n)
    assert_nan_allclose(actual_array, ref_mfi(*col_list, n))


def test_mfi_hand_computed():
    tp_array = np.array([10.0, 11.0, 10.0, 10.0])
    volume_array = np.array([1.0, 2.0, 3.0, 4.0])
    # flows: t1 +22, t2 -30, t3 neutral (excluded)
    actual_array = be.mfi(tp_array, tp_array, tp_array, volume_array, 2)
    assert_nan_allclose(actual_array, [np.nan, np.nan, 100 * 22 / 52, 0.0])
    # only positive flows -> 100
    assert (
        be.mfi(tp_array[:2], tp_array[:2], tp_array[:2], volume_array[:2], 1)[1] == 100
    )


def test_mfi_edge_cases():
    flat_array = np.full(20, 5.0)
    volume_array = np.full(20, 1000.0)
    assert np.all(be.mfi(flat_array, flat_array, flat_array, volume_array, 5)[5:] == 50)
    # zero volume -> no flow -> 50
    rising_array = np.arange(1.0, 21.0)
    zero_vol_array = np.zeros(20)
    assert np.all(
        be.mfi(rising_array, rising_array, rising_array, zero_vol_array, 5)[5:] == 50
    )
    short_array = np.arange(1.0, 6.0)
    assert np.isnan(be.mfi(short_array, short_array, short_array, short_array, 5)).all()


#########################
#### Returns, z-score ###
#########################
@pytest.mark.parametrize("frequency", list(Frequency))
def test_period_returns_matches_reference(prices_df, frequency):
    window = ref_window(frequency)
    close_list = prices_df.close.tolist()
    assert_nan_allclose(
        be.period_returns(np.array(close_list), window),
        ref_period_returns(close_list, window),
    )


def test_period_returns_hand_and_edge():
    close_array = np.array([100.0, 110.0, 121.0])
    assert_nan_allclose(be.period_returns(close_array, 1), [np.nan, 0.1, 0.1])
    assert_nan_allclose(be.period_returns(close_array, 2), [np.nan, np.nan, 0.21])
    assert np.isnan(be.period_returns(close_array, 3)).all()


@pytest.mark.parametrize("frequency", list(Frequency))
def test_get_returns_df_window(frequency):
    prices_df = make_prices_df(600)
    window = ref_window(frequency)
    if prices_df.shape[0] <= 2 * window:
        with pytest.raises(Exception, match="too short"):
            TechnicalAnalysis(prices_df).get_returns_df(frequency)
        return
    returns_df = TechnicalAnalysis(prices_df).get_returns_df(frequency)
    expected_list = ref_period_returns(prices_df.close.tolist(), window)[window:]
    assert returns_df.index[0] == window
    assert_nan_allclose(returns_df["return"].to_numpy(), expected_list)


def test_expanding_zscore_matches_reference():
    rng_obj = np.random.default_rng(0)
    value_array = rng_obj.normal(0.01, 0.05, 300)
    value_array[:5] = np.nan
    value_array[[50, 120]] = np.nan  # gaps are skipped
    assert_nan_allclose(
        be.expanding_zscore(value_array), ref_zscore(value_array.tolist())
    )


def test_expanding_zscore_hand_and_no_lookahead():
    value_array = np.array([1.0, 2.0, 3.0, 10.0])
    expected_list = [np.nan, np.nan, 1.5 / statistics.stdev([1, 2]), 8.0]
    assert_nan_allclose(be.expanding_zscore(value_array), expected_list)
    # changing a future value must not change past z-scores
    changed_array = value_array.copy()
    changed_array[3] = -500.0
    assert_nan_allclose(be.expanding_zscore(changed_array)[:3], expected_list[:3])
    assert np.isnan(be.expanding_zscore(np.array([1.0]))).all()


def test_expanding_zscore_numerical_stability_large_offset():
    """Values with a large mean and small dispersion (sum-of-squares cancellation)."""
    rng_obj = np.random.default_rng(0)
    value_array = 1e4 + rng_obj.normal(0, 1e-3, 200)
    assert_nan_allclose(
        be.expanding_zscore(value_array), ref_zscore(value_array.tolist()), rtol=1e-6
    )


#########################
#### Trade simulation ###
#########################
@pytest.mark.parametrize("seed", range(30))
def test_simulate_trades_matches_reference(seed):
    rng_obj = np.random.default_rng(seed)
    n = int(rng_obj.integers(1, 300))
    is_buy_array = rng_obj.random(n) < rng_obj.uniform(0.01, 0.5)
    is_sell_array = rng_obj.random(n) < rng_obj.uniform(0.01, 0.5)
    entry_array, exit_array = be.simulate_trades(is_buy_array, is_sell_array)
    entry_list, exit_list = ref_simulate(is_buy_array.tolist(), is_sell_array.tolist())
    assert entry_array.tolist() == entry_list
    assert exit_array.tolist() == exit_list


def test_simulate_trades_hand_and_edge():
    # sell while flat ignored, repeated buys ignored, coinciding signals ignored
    is_buy_list = [0, 1, 1, 0, 1, 1, 0, 0]
    is_sell_list = [1, 0, 0, 1, 1, 0, 1, 1]
    entry_array, exit_array = be.simulate_trades(is_buy_list, is_sell_list)
    assert entry_array.tolist() == [1, 5] and exit_array.tolist() == [3, 6]
    # only coinciding signals -> nothing
    entry_array, exit_array = be.simulate_trades([1, 1], [1, 1])
    assert entry_array.size == 0 and exit_array.size == 0
    # no signals at all
    entry_array, exit_array = be.simulate_trades(np.zeros(5), np.zeros(5))
    assert entry_array.size == 0 and exit_array.size == 0
    # only sells
    entry_array, exit_array = be.simulate_trades([0, 0], [1, 1])
    assert entry_array.size == 0 and exit_array.size == 0


def test_strategy_return_hand_computed():
    high_array = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    low_array = np.array([9.0, 10.0, 11.0, 12.0, 13.0])
    # closed trade 1 -> 3, open trade at 4 valued at last low
    ret, trade_ret_array = be.strategy_return(
        np.array([1, 4]), np.array([3]), high_array, low_array
    )
    assert trade_ret_array.tolist() == pytest.approx([12 / 11 - 1])
    assert ret == pytest.approx((12 / 11) * (13 / 14) - 1)
    ret_closed, _ = be.strategy_return(
        np.array([1, 4]), np.array([3]), high_array, low_array, mark_to_market=False
    )
    assert ret_closed == pytest.approx(12 / 11 - 1)
    empty_array = np.array([], dtype=int)
    ret_empty, trade_ret_array = be.strategy_return(
        empty_array, empty_array, high_array, low_array
    )
    assert ret_empty == 0.0 and trade_ret_array.size == 0


def test_threshold_signals_hand():
    indicator_array = np.array([np.nan, 20.0, 50.0, 80.0, 30.0])
    is_buy_array, is_sell_array = be.threshold_signals(indicator_array, 30, 70)
    assert is_buy_array.tolist() == [False, False, True, False, False]
    assert is_sell_array.tolist() == [False, False, False, False, True]


@pytest.mark.parametrize("mark_to_market", [True, False])
def test_grid_threshold_backtest_matches_reference(prices_df, mark_to_market):
    close_list = prices_df.close.tolist()
    indicator_list = ref_rsi(close_list, 14)
    high_list, low_list = prices_df.high.tolist(), prices_df.low.tolist()
    buy_level_array = np.array([20.0, 30.0, 45.0, 60.0])
    sell_level_array = np.array([40.0, 55.0, 70.0, 81.0])  # some overlap with buy
    grid_array = be.grid_threshold_backtest(
        np.array(indicator_list),
        np.array(high_list),
        np.array(low_list),
        buy_level_array,
        sell_level_array,
        mark_to_market,
    )
    for i, buy_level in enumerate(buy_level_array):
        for j, sell_level in enumerate(sell_level_array):
            expected, _, _ = ref_threshold_backtest(
                indicator_list,
                high_list,
                low_list,
                buy_level,
                sell_level,
                mark_to_market,
                cost=0.0,
            )
            assert grid_array[i, j] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_grid_threshold_backtest_hand_example():
    # day1 indicator 20 -> buy day2 @high 12; day2 indicator 80 -> sell day3 @low 12
    indicator_array = np.array([50.0, 20.0, 80.0, 50.0, 50.0])
    high_array = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    low_array = np.array([9.0, 10.0, 11.0, 12.0, 13.0])
    grid_array = be.grid_threshold_backtest(
        indicator_array, high_array, low_array, np.array([30.0]), np.array([70.0])
    )
    assert grid_array[0, 0] == pytest.approx(12 / 12 - 1)
    # open position at the end: buy day 2, never sold -> last low 13 / 12
    grid_array = be.grid_threshold_backtest(
        indicator_array, high_array, low_array, np.array([30.0]), np.array([90.0])
    )
    assert grid_array[0, 0] == pytest.approx(13 / 12 - 1)


#########################
#### TechnicalAnalysis ##
#########################
def test_technical_analysis_rsi_mfi_alignment(prices_df):
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    assert list(rsi_df.columns) == ["RSI"]
    assert rsi_df.index[0] == 14 and rsi_df.index[-1] == prices_df.index[-1]
    assert_nan_allclose(
        rsi_df.RSI.to_numpy(), ref_rsi(prices_df.close.tolist(), 14)[14:]
    )
    mfi_df = TechnicalAnalysis(prices_df).compute_mfi(14)
    assert list(mfi_df.columns) == ["MFI"] and mfi_df.index[0] == 14


def test_technical_analysis_nan_rows():
    prices_df = make_prices_df(200)
    prices_df.loc[[50, 120], "close"] = np.nan
    prices_df.loc[80, "volume"] = np.nan
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    assert 50 not in rsi_df.index and 120 not in rsi_df.index
    assert 80 in rsi_df.index and rsi_df.index[-1] == 199
    clean_df = prices_df.dropna(subset=["close"])
    expected_series = pd.Series(
        ref_rsi(clean_df.close.tolist(), 14), index=clean_df.index
    )
    assert_nan_allclose(rsi_df.RSI.to_numpy(), expected_series.dropna().to_numpy())
    mfi_df = TechnicalAnalysis(prices_df).compute_mfi(14)
    assert {50, 80, 120}.isdisjoint(mfi_df.index)


def test_technical_analysis_short_series():
    prices_df = make_prices_df(10)
    assert TechnicalAnalysis(prices_df).compute_rsi(14).empty
    assert TechnicalAnalysis(prices_df).compute_mfi(14).empty


#########################
#### PLStrategy #########
#########################
def make_signal_df(n: int, seed: int) -> pd.DataFrame:
    rng_obj = np.random.default_rng(seed)
    signal_df = make_prices_df(n, seed)
    is_buy_array = rng_obj.random(n) < 0.05
    is_sell_array = rng_obj.random(n) < 0.05
    signal_df["buy"] = -1 * is_buy_array
    signal_df["sell"] = 1 * is_sell_array
    signal_df["buy&sell"] = (
        signal_df.buy * signal_df.high + signal_df.sell * signal_df.low
    )
    return signal_df


@pytest.mark.parametrize("seed", range(10))
def test_pl_strategy_ret_style_matches_reference(seed):
    """Ret-style input: coinciding days already zeroed in ``buy&sell``."""
    signal_df = make_signal_df(400, seed)
    both_array = ((signal_df.buy == -1) & (signal_df.sell == 1)).to_numpy()
    signal_df.loc[both_array, "buy&sell"] = 0
    ret_buy_hold, ret_strategy, trade_list = PLStrategy(signal_df).compute_pl()
    entry_list, exit_list = ref_simulate(
        (signal_df.buy == -1).tolist(), (signal_df.sell == 1).tolist()
    )
    high_list, low_list = signal_df.high.tolist(), signal_df.low.tolist()
    assert ret_strategy == pytest.approx(
        ref_strategy_return(entry_list, exit_list, high_list, low_list), rel=1e-12
    )
    assert ret_buy_hold == pytest.approx(low_list[-1] / (high_list[0] * 1.001) - 1)
    assert trade_list == ref_trade_list(
        entry_list, exit_list, signal_df.date.tolist(), high_list, low_list
    )


def test_pl_strategy_coinciding_signals_do_nothing():
    """RSI/MFI-style input (``buy&sell`` = -high + low, not zeroed): a day
    flagged both buy and sell must do nothing."""
    signal_df = pd.DataFrame(
        {
            "date": [date(2020, 1, d) for d in range(1, 5)],
            "high": [10.0, 11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0, 12.0],
            "buy": [0, -1, 0, 0],
            "sell": [0, 1, 0, 0],
        }
    )
    signal_df["buy&sell"] = (
        signal_df.buy * signal_df.high + signal_df.sell * signal_df.low
    )
    _, ret_strategy, trade_list = PLStrategy(signal_df).compute_pl()
    assert trade_list == [] and ret_strategy == 0.0


def test_pl_strategy_open_position_and_no_trades():
    signal_df = pd.DataFrame(
        {
            "date": [date(2020, 1, d) for d in range(1, 5)],
            "high": [10.0, 11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0, 12.0],
            "buy": [0, -1, 0, 0],
            "sell": [1, 0, 0, 0],  # sell while flat -> nothing
        }
    )
    signal_df["buy&sell"] = (
        signal_df.buy * signal_df.high + signal_df.sell * signal_df.low
    )
    ret_buy_hold, ret_strategy, trade_list = PLStrategy(signal_df).compute_pl()
    #: only the entry is paid; the price of the trade is the market one
    assert ret_buy_hold == pytest.approx(12 / 10.01 - 1)
    assert ret_strategy == pytest.approx(12 / 11.011 - 1)
    assert trade_list == [(date(2020, 1, 2), "buy", 11.0)]
    _, ret_closed, _ = PLStrategy(signal_df, mark_to_market=False).compute_pl()
    assert ret_closed == 0.0
    signal_df[["buy", "sell", "buy&sell"]] = 0
    _, ret_none, trade_list = PLStrategy(signal_df).compute_pl()
    assert ret_none == 0.0 and trade_list == []


#########################
#### RSI / MFI grid #####
#########################
def ref_indicator_series(
    prices_df: pd.DataFrame, indicator: str, days: int
) -> pd.Series:
    if indicator == "rsi":
        clean_df = prices_df.dropna(subset=["close"])
        value_list = ref_rsi(clean_df.close.tolist(), days)
    else:
        clean_df = prices_df.dropna(subset=["high", "low", "close", "volume"])
        value_list = ref_mfi(
            *[clean_df[k].tolist() for k in ("high", "low", "close", "volume")], days
        )
    return pd.Series(value_list, index=clean_df.index).dropna()


@pytest.mark.parametrize(
    "indicator,days,min_buy,min_sell",
    [("rsi", 14, 20, 54), ("rsi", 62, 30, 60), ("mfi", 17, 20, 54), ("mfi", 5, 40, 40)],
)
def test_compute_rsi_mfi_grid(prices_df, indicator, days, min_buy, min_sell):
    grid_df = compute_rsi_mfi(indicator, min_buy, min_sell, prices_df, days)
    buy_level_list = list(range(min_buy, 47, 2))
    sell_level_list = list(range(min_sell, 82, 2))
    assert len(grid_df) == len(buy_level_list) * len(sell_level_list)
    assert sorted(set(grid_df.buy_level)) == buy_level_list
    assert sorted(set(grid_df.sell_level)) == sell_level_list
    indicator_series = ref_indicator_series(prices_df, indicator, days)
    joined_df = prices_df.join(indicator_series.rename("ind")).dropna()
    indicator_list = joined_df.ind.tolist()
    high_list, low_list = joined_df.high.tolist(), joined_df.low.tolist()
    for row_obj in grid_df.sample(20, random_state=1).itertuples():
        expected, _, _ = ref_threshold_backtest(
            indicator_list, high_list, low_list, row_obj.buy_level, row_obj.sell_level
        )
        assert row_obj.ret_strategy == pytest.approx(expected, rel=1e-9, abs=1e-12)
        assert row_obj.days == days


def test_compute_rsi_mfi_nan_rows_and_short():
    prices_df = make_prices_df(400)
    prices_df.loc[[100, 250], "close"] = np.nan
    grid_df = compute_rsi_mfi("rsi", 30, 70, prices_df, 14)
    indicator_series = ref_indicator_series(prices_df, "rsi", 14)
    joined_df = prices_df.join(indicator_series.rename("ind")).dropna()
    for row_obj in grid_df.itertuples():
        expected, _, _ = ref_threshold_backtest(
            joined_df.ind.tolist(),
            joined_df.high.tolist(),
            joined_df.low.tolist(),
            row_obj.buy_level,
            row_obj.sell_level,
        )
        assert row_obj.ret_strategy == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert compute_rsi_mfi("rsi", 30, 70, make_prices_df(10), 14).empty
    with pytest.raises(Exception, match="not valid"):
        compute_rsi_mfi("xyz", 30, 70, prices_df, 14)


def test_parallel_computing_rsi_mfi(prices_df):
    days_list = [14, 30]
    grid_df = parallel_computing_rsi_mfi("rsi", 40, 70, prices_df, days_list)
    expected_df = pd.concat(
        [compute_rsi_mfi("rsi", 40, 70, prices_df, days) for days in days_list],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(grid_df, expected_df)
    assert len(grid_df) == len(days_list) * len(range(40, 47, 2)) * len(
        range(70, 82, 2)
    )


#########################
#### compute_trades_and_performance
#########################
def test_compute_trades_and_performance_matches_reference(prices_df):
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, 30, 70)
    trade_list, n_trade, last_value = (
        performance_obj.trade_list,
        performance_obj.n_trade,
        performance_obj.last_value,
    )
    assert last_value == rsi_df.sort_index().iloc[-1, 0]
    joined_df = prices_df.join(rsi_df).dropna().reset_index(drop=True)
    expected, entry_list, exit_list = ref_threshold_backtest(
        joined_df.RSI.tolist(), joined_df.high.tolist(), joined_df.low.tolist(), 30, 70
    )
    assert performance_obj.ret_strategy == pytest.approx(expected, rel=1e-12)
    assert trade_list == ref_trade_list(
        entry_list,
        exit_list,
        joined_df.date.tolist(),
        joined_df.high.tolist(),
        joined_df.low.tolist(),
    )
    assert n_trade == len(exit_list)
    # consistent with the grid
    grid_df = compute_rsi_mfi("rsi", 30, 70, prices_df, 14)
    grid_value = grid_df.query(
        "buy_level == 30 and sell_level == 70"
    ).ret_strategy.iloc[0]
    assert performance_obj.ret_strategy == pytest.approx(grid_value, rel=1e-12)


def test_compute_trades_and_performance_latest_value_unsorted_index(prices_df):
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    shuffled_df = rsi_df.sample(frac=1.0, random_state=0)
    performance_obj = compute_trades_and_performance(prices_df, shuffled_df, 30, 70)
    assert performance_obj.last_value == rsi_df.iloc[-1, 0]


def test_compute_trades_and_performance_no_trades(prices_df):
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, -1, 101)
    assert (
        performance_obj.trade_list == []
        and performance_obj.n_trade == 0
        and performance_obj.last_trade_date is None
    )
    assert performance_obj.ret_strategy == 0.0


def test_compute_trades_and_performance_overlapping_levels(prices_df):
    """buy_level > sell_level: days flagged both must do nothing, as in the grid."""
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, 60, 40)
    joined_df = prices_df.join(rsi_df).dropna().reset_index(drop=True)
    expected, _, _ = ref_threshold_backtest(
        joined_df.RSI.tolist(), joined_df.high.tolist(), joined_df.low.tolist(), 60, 40
    )
    assert performance_obj.ret_strategy == pytest.approx(expected, rel=1e-12)


def test_compute_trades_and_performance_short_series():
    """Series shorter than n: indicator is empty; must not crash."""
    prices_df = make_prices_df(10)
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, 30, 70)
    assert performance_obj.trade_list == []


#########################
#### Returns distribution
#########################
RET_PARAM_LIST = [
    (-1.25, Frequency.MENSILE, 2.75, Frequency.GIORNALIERA),
    (-0.5, Frequency.SETTIMANALE, 0.5, Frequency.SETTIMANALE),
    (1.0, Frequency.GIORNALIERA, -1.0, Frequency.MENSILE),  # coinciding signals
    (0.0, Frequency.MENSILE, 0.0, Frequency.SETTIMANALE),
]


@pytest.mark.parametrize("params_tuple", RET_PARAM_LIST)
def test_compute_ret_matches_reference(prices_df, params_tuple):
    buy_level, freq_buy, sell_level, freq_sell = params_tuple
    expected_dict = ref_ret_strategy(
        prices_df, buy_level, freq_buy, sell_level, freq_sell
    )
    result_df, trade_list = compute_ret(
        prices_df, [(buy_level, freq_buy), (sell_level, freq_sell)]
    )
    assert result_df.ret_strategy[0] == pytest.approx(
        expected_dict["ret_strategy"], rel=1e-9
    )
    assert result_df.ret_buy_hold[0] == pytest.approx(
        expected_dict["ret_buy_hold"], rel=1e-12
    )
    assert [(d, op) for d, op, _ in trade_list] == [
        (d, op) for d, op, _ in expected_dict["trade_list"]
    ]
    np.testing.assert_allclose(
        [p for *_, p in trade_list], [p for *_, p in expected_dict["trade_list"]]
    )


@pytest.mark.parametrize("params_tuple", RET_PARAM_LIST[:2])
def test_distribution_analysis_matches_reference(prices_df, params_tuple):
    buy_level, freq_buy, sell_level, freq_sell = params_tuple
    expected_dict = ref_ret_strategy(
        prices_df, buy_level, freq_buy, sell_level, freq_sell
    )
    performance_obj = compute_trades_and_performance_distribution_analysis(
        prices_df, [(buy_level, freq_buy), (sell_level, freq_sell)]
    )
    detail_df, trade_list = (
        performance_obj.tech_indicator_df,
        performance_obj.trade_list,
    )
    start = expected_dict["start"]
    assert detail_df.date.iloc[0] == prices_df.date.iloc[start]
    assert_nan_allclose(
        detail_df.coeff_norm_buy.to_numpy(), expected_dict["zbuy_list"][start:]
    )
    assert_nan_allclose(
        detail_df.coeff_norm_sell.to_numpy(), expected_dict["zsell_list"][start:]
    )
    assert trade_list == expected_dict["trade_list"]
    assert performance_obj.ret_strategy == pytest.approx(
        expected_dict["ret_strategy"], rel=1e-9
    )
    assert performance_obj.ret_buy_hold == pytest.approx(
        expected_dict["ret_buy_hold"], rel=1e-12
    )


def test_ret_strategy_nan_rows():
    prices_df = make_prices_df(600)
    prices_df.loc[[100, 400], ["high", "low", "close"]] = np.nan
    params_list = [(-0.5, Frequency.SETTIMANALE), (0.5, Frequency.GIORNALIERA)]
    expected_dict = ref_ret_strategy(
        prices_df, -0.5, Frequency.SETTIMANALE, 0.5, Frequency.GIORNALIERA
    )
    result_df, trade_list = compute_ret(prices_df, params_list)
    assert result_df.ret_strategy[0] == pytest.approx(
        expected_dict["ret_strategy"], rel=1e-9
    )
    assert trade_list == expected_dict["trade_list"]


def test_ret_strategy_no_trades(prices_df):
    params_list = [(-100.0, Frequency.MENSILE), (100.0, Frequency.MENSILE)]
    result_df, trade_list = compute_ret(prices_df, params_list)
    assert trade_list == [] and result_df.ret_strategy[0] == 0.0
    performance_obj = compute_trades_and_performance_distribution_analysis(
        prices_df, params_list
    )
    assert (
        performance_obj.trade_list == []
        and performance_obj.n_trades == 0
        and performance_obj.ret_strategy == 0.0
    )


def test_ret_strategy_first_sample_day_cannot_trade():
    prices_df = make_prices_df(300)
    engine_obj = RetDistributionBacktest(prices_df)
    result_dict = engine_obj.run(
        100.0, Frequency.GIORNALIERA, 100.0, Frequency.GIORNALIERA
    )
    # buy always true from the first available z: entry must be start + 1
    assert result_dict["entry_array"].tolist() == [result_dict["start"] + 1]


def test_ret_strategy_flat_and_short_prices():
    flat_df = make_prices_df(300)
    flat_df[["high", "low", "close"]] = 10.0
    with pytest.raises(Exception, match="not enough long"):
        compute_ret(flat_df, [(0.0, Frequency.MENSILE), (0.0, Frequency.SETTIMANALE)])
    with pytest.raises(Exception, match="too short"):
        compute_ret(
            make_prices_df(30), [(0.0, Frequency.MENSILE), (0.0, Frequency.SETTIMANALE)]
        )


def test_parallel_computing_ret_grid():
    prices_df = make_prices_df(500)
    grid_df = parallel_computing_ret(1.5, 2.0, prices_df)
    buy_level_list = list(np.arange(1.5, 3, 0.25))
    sell_level_list = list(np.arange(2.0, 3, 0.25))
    freq_list = [Frequency.MENSILE, Frequency.SETTIMANALE, Frequency.GIORNALIERA]
    expected_set = {
        (b, fb.name, s, fs.name)
        for b in buy_level_list
        for fb in freq_list
        for s in sell_level_list
        for fs in freq_list
        if (b, fb) != (s, fs)
    }
    actual_set = set(
        zip(
            grid_df.buy_level,
            grid_df.frequency_buy,
            grid_df.sell_level,
            grid_df.frequency_sell,
        )
    )
    assert len(grid_df) == len(expected_set) and actual_set == expected_set
    for row_obj in grid_df.sample(8, random_state=0).itertuples():
        expected_dict = ref_ret_strategy(
            prices_df,
            row_obj.buy_level,
            Frequency[row_obj.frequency_buy],
            row_obj.sell_level,
            Frequency[row_obj.frequency_sell],
        )
        assert row_obj.ret_strategy == pytest.approx(
            expected_dict["ret_strategy"], rel=1e-9
        )


def test_parallel_computing_ret_full_grid_size():
    grid_df = parallel_computing_ret(-2.75, -2.75, make_prices_df(400))
    assert len(grid_df) == 69 * 69 - 69


#########################
#### Regressions ########
#########################
def test_pl_strategy_empty_df():
    empty_df = pd.DataFrame(columns=["date", "high", "low", "buy", "sell", "buy&sell"])
    ret_buy_hold, ret_strategy, trade_list = PLStrategy(empty_df).compute_pl()
    assert math.isnan(ret_buy_hold) and ret_strategy == 0.0 and trade_list == []


def test_compute_trades_and_performance_short_series_outputs():
    prices_df = make_prices_df(10)
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, 30, 70)
    assert performance_obj.trade_list == [] and performance_obj.n_trade == 0
    assert (
        math.isnan(performance_obj.last_value)
        and performance_obj.last_trade_date is None
    )
    assert performance_obj.suggestion == "no trade"
    assert performance_obj.ret_list == [] and performance_obj.days_list == []
    assert performance_obj.ret_strategy == 0.0


def test_compute_trades_and_performance_datetime64_dates():
    prices_df = make_prices_df(400)
    prices_df["date"] = pd.to_datetime(prices_df["date"])
    rsi_df = TechnicalAnalysis(prices_df).compute_rsi(14)
    performance_obj = compute_trades_and_performance(prices_df, rsi_df, 40, 60)
    trade_list, days_trade_list = performance_obj.trade_list, performance_obj.days_list
    assert len(trade_list) >= 2
    # durations (in days) from the trade dates, computed independently
    expected_days_list = []
    for k in range(0, len(trade_list) - 1, 2):
        (buy_date, buy_op, _), (sell_date, sell_op, _) = (
            trade_list[k],
            trade_list[k + 1],
        )
        assert (buy_op, sell_op) == ("buy", "sell")
        expected_days_list.append(
            (pd.Timestamp(sell_date) - pd.Timestamp(buy_date)).days
        )
    assert days_trade_list == expected_days_list
    assert performance_obj.mean_days == pytest.approx(np.mean(expected_days_list))
    # same results as with date objects
    date_prices_df = make_prices_df(400)
    date_performance_obj = compute_trades_and_performance(
        date_prices_df, TechnicalAnalysis(date_prices_df).compute_rsi(14), 40, 60
    )
    assert date_performance_obj.days_list == days_trade_list
    assert date_performance_obj.ret_strategy == pytest.approx(
        performance_obj.ret_strategy, rel=1e-12
    )


def test_compute_rsi_mfi_empty_columns():
    empty_df = compute_rsi_mfi("rsi", 30, 70, make_prices_df(10), 14)
    full_df = compute_rsi_mfi("rsi", 30, 70, make_prices_df(200), 14)
    assert empty_df.empty
    assert set(empty_df.columns) == set(full_df.columns)
    assert {"buy_level", "sell_level"} <= set(empty_df.columns)


#########################
#### Degenerate z-score #
#########################
@pytest.mark.parametrize(
    "value_list",
    [
        [1.0, 1.0, 1.0, 2.0],
        [5.0, 5.0, 5.0, 5.0, -7.0],
        [-3.0, -3.0, 4.0],
        [1e6, 1e6, 1e6, 1e6 + 1.0],
        [0.1 + 0.2, 0.3, 0.3, 0.3, 0.31],  # past std ~ 1e-17: below tolerance
    ],
)
def test_expanding_zscore_degenerate_past_is_nan(value_list):
    zscore_array = be.expanding_zscore(np.array(value_list))
    assert not np.isinf(zscore_array).any()
    assert np.isnan(zscore_array).all()


def test_expanding_zscore_degenerate_then_dispersed():
    value_array = np.array([1.0, 1.0, 1.0, 2.0, 3.0, np.nan, 1.0])
    zscore_array = be.expanding_zscore(value_array)
    assert np.isnan(zscore_array[:4]).all()
    past_list = [1.0, 1.0, 1.0, 2.0]
    assert zscore_array[4] == pytest.approx(
        (3.0 - statistics.fmean(past_list)) / statistics.stdev(past_list)
    )
    assert np.isnan(zscore_array[5])
    past_list = [1.0, 1.0, 1.0, 2.0, 3.0]
    assert zscore_array[6] == pytest.approx(
        (1.0 - statistics.fmean(past_list)) / statistics.stdev(past_list)
    )


def test_expanding_zscore_small_but_real_dispersion_kept():
    """Tiny relative dispersion above the 1e-12 tolerance still gives a z-score."""
    value_array = np.array([1.0, 1.0 + 1e-9, 1.0, 1.0 + 1e-9, 1.0 + 5e-9])
    zscore_array = be.expanding_zscore(value_array)
    assert np.isfinite(zscore_array[2:]).all()
    assert_nan_allclose(zscore_array, ref_zscore(value_array.tolist()), rtol=1e-6)


def test_ret_strategy_degenerate_past_gives_no_signal():
    """Flat closes then a jump: the jump day has no z-score, hence no signal."""
    prices_df = make_prices_df(300)
    close_array = prices_df["close"].to_numpy().copy()
    close_array[60:] = close_array[60:] * 101.0 / close_array[60]
    close_array[:60] = 100.0
    prices_df["close"] = close_array
    engine_obj = RetDistributionBacktest(prices_df)
    zscore_array = engine_obj.zscore(Frequency.GIORNALIERA)
    assert np.isnan(zscore_array[:61]).all()  # day 60: +inf before the fix
    assert np.isfinite(zscore_array[61:]).all()
    for level in np.arange(-2.75, 3, 0.25):
        assert not engine_obj._signal("buy", level, Frequency.GIORNALIERA)[61]
        assert not engine_obj._signal("sell", level, Frequency.GIORNALIERA)[61]
    result_dict = engine_obj.run(
        -2.75, Frequency.GIORNALIERA, 2.75, Frequency.GIORNALIERA
    )
    assert result_dict["start"] == 61


#########################
#### Synchronous API ####
#########################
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


@pytest.fixture(scope="module")
def cmd_cli_module():
    return import_offline("market_valuation.cmd_cli")


def test_no_async_left_in_package():
    package_path = Path(market_valuation.__file__).parent
    offender_list = []
    for file_path in package_path.rglob("*.py"):
        tree_obj = ast.parse(file_path.read_text())
        for node_obj in ast.walk(tree_obj):
            if isinstance(node_obj, (ast.AsyncFunctionDef, ast.Await)):
                offender_list.append((file_path.name, node_obj.lineno))
            elif isinstance(node_obj, (ast.Import, ast.ImportFrom)):
                name_list = [alias_obj.name for alias_obj in node_obj.names]
                module_name = getattr(node_obj, "module", None) or ""
                if "asyncio" in name_list or module_name == "asyncio":
                    offender_list.append((file_path.name, node_obj.lineno))
            elif (
                isinstance(node_obj, (ast.keyword, ast.arg))
                and node_obj.arg == "batch_run"
            ):
                offender_list.append((file_path.name, node_obj.lineno))
    assert offender_list == []


def test_grid_functions_are_sync():
    for func_obj in (
        parallel_computing_rsi_mfi,
        parallel_computing_ret,
        ew.parallel_compute_elliott_waves,
    ):
        assert not inspect.iscoroutinefunction(func_obj), func_obj.__name__
        assert "batch_run" not in inspect.signature(func_obj).parameters
    assert list(inspect.signature(ew.parallel_compute_elliott_waves).parameters) == [
        "ticker",
        "prices_df",
        "progress_callback",
        "cost_rate",
    ]


def test_cmd_cli_functions_are_sync(cmd_cli_module):
    for name in (
        "backtest_all",
        "backtesting_rsi_mfi",
        "backtesting_ret",
        "backtesting_elliott_waves",
        "compute_fair_value",
        "main_backtesting_rsi_mfi",
        "update_fair_value",
    ):
        func_obj = getattr(cmd_cli_module, name)
        assert not inspect.iscoroutinefunction(func_obj), name
        assert "batch_run" not in inspect.signature(func_obj).parameters, name


def test_backtest_all_downloads_prices_once(cmd_cli_module, monkeypatch):
    shared_df = make_prices_df(50)
    price_call_list = []
    call_dict = {}

    def fake_prices(self, ticker, *args, **kwargs):
        price_call_list.append((ticker, args, kwargs))
        return shared_df

    def make_fake(name):
        def fake(**kwargs):
            call_dict[name] = kwargs
            return {"name": name}

        return fake

    monkeypatch.setattr(
        cmd_cli_module.YahooQueryAdapter, "get_historical_prices", fake_prices
    )
    for name in (
        "compute_fair_value",
        "backtesting_rsi_mfi",
        "backtesting_ret",
        "backtesting_elliott_waves",
    ):
        monkeypatch.setattr(cmd_cli_module, name, make_fake(name))

    result_tuple = cmd_cli_module.backtest_all(ticker="TST", period="10y")

    assert len(price_call_list) == 1
    assert price_call_list[0][0] == "TST"
    assert (
        "10y" in price_call_list[0][1] or price_call_list[0][2].get("period") == "10y"
    )
    assert isinstance(result_tuple, tuple) and len(result_tuple) == 4
    assert [res_dict["name"] for res_dict in result_tuple] == [
        "compute_fair_value",
        "backtesting_rsi_mfi",
        "backtesting_ret",
        "backtesting_elliott_waves",
    ]
    assert "prices_df" not in call_dict["compute_fair_value"]
    assert call_dict["compute_fair_value"]["ticker"] == "TST"
    for name in ("backtesting_rsi_mfi", "backtesting_ret", "backtesting_elliott_waves"):
        assert call_dict[name]["prices_df"] is shared_df, name
        assert call_dict[name]["ticker"] == "TST"
        assert call_dict[name]["period"] == "10y"


def test_backtest_all_default_period_max(cmd_cli_module, monkeypatch):
    period_list = []
    monkeypatch.setattr(
        cmd_cli_module.Company,
        "get_historical_prices",
        lambda self, **kwargs: period_list.append(kwargs.get("period")) or None,
    )
    for name in (
        "compute_fair_value",
        "backtesting_rsi_mfi",
        "backtesting_ret",
        "backtesting_elliott_waves",
    ):
        monkeypatch.setattr(cmd_cli_module, name, lambda **kwargs: {})
    assert cmd_cli_module.backtest_all(ticker="TST") == ({}, {}, {}, {})
    assert period_list == ["max"]


@pytest.mark.parametrize(
    "wrapper_name,method_name",
    [
        ("backtesting_rsi_mfi", "backtesting_rsi_mfi_strategy"),
        ("backtesting_ret", "backtesting_distribution_ret_strategy"),
        ("backtesting_elliott_waves", "backtesting_elliott_waves_strategy"),
    ],
)
def test_strategy_wrappers_forward_prices(
    cmd_cli_module, monkeypatch, wrapper_name, method_name
):
    """The given prices reach BackTesting: no download inside the wrapper."""
    given_df = make_prices_df(40)
    seen_list = []

    def no_download(self, *args, **kwargs):
        raise AssertionError("prices must not be downloaded")

    def fake_strategy(self):
        seen_list.append(self.prices_analysis is given_df)
        return {}

    monkeypatch.setattr(
        cmd_cli_module.YahooQueryAdapter, "get_historical_prices", no_download
    )
    monkeypatch.setattr(cmd_cli_module, "DBGateway", lambda: None)
    monkeypatch.setattr(cmd_cli_module.BackTesting, method_name, fake_strategy)
    getattr(cmd_cli_module, wrapper_name)(ticker="TST", prices_df=given_df)
    assert seen_list == [True]


#########################
#### Elliott waves grid #
#########################
def test_elliott_param_grid_size():
    grid_dict = ew.ELLIOTT_PARAM_GRID_DICT
    assert [len(value_list) for value_list in grid_dict.values()] == [5, 5, 5, 1]
    assert math.prod(len(value_list) for value_list in grid_dict.values()) == 125


def test_parallel_compute_elliott_waves_synthetic():
    prices_df = make_prices_df(300)
    result_df = ew.parallel_compute_elliott_waves("TEST", prices_df)
    assert isinstance(result_df, pd.DataFrame)
    assert len(result_df) == 125
    assert result_df.index.tolist() == list(range(125))
    param_name_list = [
        name for name in ew.ELLIOTT_PARAM_GRID_DICT if name in result_df.columns
    ]
    assert len(param_name_list) == 4
    expected_set = set(
        itertools.product(
            *[ew.ELLIOTT_PARAM_GRID_DICT[name] for name in param_name_list]
        )
    )
    actual_set = set(result_df[param_name_list].itertuples(index=False, name=None))
    assert actual_set == expected_set
    # same result as the sequential wrapper for one combination
    combination_tuple = (10, 0.4, 0.2, "daily")
    single_df = ew.wrapper_compute_elliott_waves("TEST", prices_df, combination_tuple)
    mask_series = np.logical_and.reduce(
        [
            result_df[name] == value
            for name, value in zip(ew.ELLIOTT_PARAM_GRID_DICT, combination_tuple)
            if name in param_name_list
        ]
    )
    pd.testing.assert_frame_equal(
        result_df.loc[mask_series].reset_index(drop=True),
        single_df.reset_index(drop=True),
        check_dtype=False,
    )


def test_parallel_compute_elliott_waves_short_series():
    """No process pool any more: a short series (few or no waves) still
    gives the full grid, with no trades where there are no events."""
    assert not hasattr(ew, "multiprocessing")
    result_df = ew.parallel_compute_elliott_waves("TEST", make_prices_df(50))
    assert isinstance(result_df, pd.DataFrame)
    assert len(result_df) == 125
    for window in (20, 30, 40):
        window_df = result_df[result_df["window_peak_through"] == window]
        assert (window_df["n_trade"] == 0).all()
        assert (window_df["suggestion_ew"] == "no trade").all()
