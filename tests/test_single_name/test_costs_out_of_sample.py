"""Transaction costs and out-of-sample (70/30) performance.

The expected values come from a day-by-day cash account and from the reference
indicators of ``test_backtest_engine.py``, not from the package kernels.
"""

import math
from datetime import date, datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from market_valuation.db.gateway import Gateway
from market_valuation.instrument import Frequency
from market_valuation.single_name import backtest_engine as be
from market_valuation.single_name import elliot_waves as ew
from market_valuation.single_name.analysis_functions import (
    TechnicalAnalysis,
    compute_ret,
    compute_rsi_mfi,
    parallel_computing_ret,
)
from market_valuation.single_name.backtesting_strategy import (
    BackTesting,
    out_of_sample_record,
)
from market_valuation.single_name.utils import (
    OutOfSamplePerformance,
    compute_trades_and_performance,
    compute_trades_and_performance_distribution_analysis,
    unique_sessions,
)
from tests.test_refactor.conftest import make_prices_df
from tests.test_refactor.test_elliott_waves_vectorized import (
    _reference_position_trades,
)
from tests.test_single_name.test_backtest_engine import (
    ref_indicator_series,
    ref_period_returns,
    ref_window,
    ref_zscore,
)

COST = 0.001


def _cash_account(
    prices_df: pd.DataFrame,
    is_buy_list: list[bool],
    is_sell_list: list[bool],
    first_row: int = 0,
    cost: float = COST,
) -> tuple[float, float, list[tuple]]:
    """Strategy return, buy & hold return and operations from ``first_row``,
    starting flat: one euro moved between cash and shares, day by day."""
    high_list, low_list = prices_df["high"].tolist(), prices_df["low"].tolist()
    cash, share_count, trade_list = 1.0, 0.0, []
    for t in range(first_row, len(prices_df)):
        if is_buy_list[t] == is_sell_list[t]:
            continue
        if is_buy_list[t] and share_count == 0:
            share_count = cash / (high_list[t] + cost * high_list[t])
            cash = 0.0
            trade_list.append((prices_df["date"].iloc[t], "buy", high_list[t]))
        elif is_sell_list[t] and share_count > 0:
            cash = share_count * (low_list[t] - cost * low_list[t])
            share_count = 0.0
            trade_list.append((prices_df["date"].iloc[t], "sell", low_list[t]))
    ret_strategy = cash + share_count * low_list[-1] - 1
    ret_buy_hold = low_list[-1] / (high_list[first_row] * (1 + cost)) - 1
    return ret_strategy, ret_buy_hold, trade_list


def _threshold_signal_lists(
    indicator_list: list[float], buy_level: float, sell_level: float
) -> tuple[list[bool], list[bool]]:
    prev_list = [math.nan, *indicator_list[:-1]]
    return [x < buy_level for x in prev_list], [x > sell_level for x in prev_list]


def _approx(value: float):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


#########################
#### Costs ##############
#########################
def test_hand_computed_costs():
    """Buy at 10, sell at 12, buy at 13, last low 14."""
    high_array = np.array([10.0, 13.0, 13.0, 15.0])
    low_array = np.array([9.0, 12.0, 12.0, 14.0])
    ret, trade_ret_array = be.strategy_return(
        np.array([0, 2]), np.array([1]), high_array, low_array, cost_rate=0.001
    )
    closed = 11.988 / 10.01  # 12 * 0.999 and 10 * 1.001
    assert trade_ret_array == pytest.approx([closed - 1])
    #: the open position pays only its entry
    assert ret == pytest.approx(closed * 14 / 13.013 - 1)
    assert be.buy_hold_return(high_array, low_array, 0.001) == pytest.approx(
        14 / 10.01 - 1
    )


def test_constants_and_kernel_default():
    assert be.TRANSACTION_COST_RATE == 0.001
    assert be.TRAIN_FRACTION == 0.7
    high_array, low_array = np.array([10.0, 11.0]), np.array([9.0, 12.0])
    assert be.buy_hold_return(high_array, low_array) == pytest.approx(0.2)
    ret, _ = be.strategy_return(np.array([0]), np.array([1]), high_array, low_array)
    assert ret == pytest.approx(0.2)
    assert math.isnan(be.buy_hold_return(np.array([]), np.array([]), 0.001))


@pytest.mark.parametrize("cost", [0.0, 0.001, 0.02])
@pytest.mark.parametrize("indicator", ["rsi", "mfi"])
def test_grid_and_single_combination_agree(indicator, cost):
    prices_df = make_prices_df(500)
    grid_df = compute_rsi_mfi(indicator, 30, 60, prices_df, 14, cost_rate=cost)
    indicator_df = getattr(TechnicalAnalysis(prices_df), f"compute_{indicator}")(14)
    indicator_list = (
        ref_indicator_series(prices_df, indicator, 14).reindex(prices_df.index).tolist()
    )
    for row_obj in grid_df.sample(12, random_state=3).itertuples():
        performance_obj = compute_trades_and_performance(
            prices_df,
            indicator_df,
            row_obj.buy_level,
            row_obj.sell_level,
            cost_rate=cost,
        )
        expected, _, trade_list = _cash_account(
            prices_df,
            *_threshold_signal_lists(
                indicator_list, row_obj.buy_level, row_obj.sell_level
            ),
            cost=cost,
        )
        assert row_obj.ret_strategy == _approx(expected)
        assert performance_obj.ret_strategy == _approx(expected)
        #: raw market prices in the trades
        assert performance_obj.trade_list == trade_list


@pytest.mark.parametrize("cost", [0.0, 0.001, 0.02])
def test_ret_grid_and_single_combination_agree(cost):
    prices_df = make_prices_df(400)
    grid_df = parallel_computing_ret(1.75, 1.75, prices_df, cost_rate=cost)
    for row_obj in grid_df.sample(10, random_state=1).itertuples():
        params_list = [
            (row_obj.buy_level, Frequency[row_obj.frequency_buy]),
            (row_obj.sell_level, Frequency[row_obj.frequency_sell]),
        ]
        performance_obj = compute_trades_and_performance_distribution_analysis(
            prices_df, params_list, cost_rate=cost
        )
        assert row_obj.ret_strategy == _approx(performance_obj.ret_strategy)
        assert row_obj.ret_buy_hold == _approx(performance_obj.ret_buy_hold)
        if cost == COST:  # default of the wrapper used by the CLI
            result_df, _ = compute_ret(prices_df, params_list)
            assert result_df["ret_strategy"].iloc[0] == _approx(row_obj.ret_strategy)


@pytest.mark.parametrize("cost", [0.0, 0.001, 0.02])
def test_elliott_grid_and_single_combination_agree(cost):
    prices_df = make_prices_df(500, seed=2)
    grid_df = ew.parallel_compute_elliott_waves("T", prices_df, cost_rate=cost)
    assert grid_df["n_trade"].max() > 0
    for row_obj in grid_df.sample(8, random_state=1).itertuples():
        result_df, _ = ew.compute_elliott_waves(
            "T",
            prices_df,
            (
                row_obj.window_peak_through,
                row_obj.perc_end_of_target_wave_2,
                row_obj.perc_end_of_target_wave_4,
                row_obj.horizon_distribution,
            ),
            cost_rate=cost,
        )
        for name in ("ret_strategy", "ret_buy_hold", "mean_ret_ew"):
            assert result_df[name].iloc[0] == _approx(getattr(row_obj, name))


#########################
#### Train size #########
#########################
@pytest.mark.parametrize(("n", "expected"), [(0, 0), (1, 0), (10, 7), (999, 699)])
def test_train_size(n, expected):
    assert be.train_size(n) == expected


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.5])
def test_train_size_rejects_fraction(fraction):
    with pytest.raises(ValueError):
        be.train_size(10, fraction)


#########################
#### Out of sample ######
#########################
SPLIT_LIST = [100, 280, 399]


@pytest.mark.parametrize("split", SPLIT_LIST)
@pytest.mark.parametrize(
    ("indicator", "levels_tuple"),
    [("rsi", (45, 55)), ("rsi", (60, 40)), ("rsi", (100, 101)), ("mfi", (40, 60))],
)
def test_indicator_out_of_sample_vs_reference(indicator, levels_tuple, split):
    prices_df = make_prices_df(400)
    indicator_list = (
        ref_indicator_series(prices_df, indicator, 14).reindex(prices_df.index).tolist()
    )
    performance_obj = compute_trades_and_performance(
        prices_df,
        getattr(TechnicalAnalysis(prices_df), f"compute_{indicator}")(14),
        *levels_tuple,
        oos_start_date=prices_df["date"].iloc[split],
    )
    oos_obj = performance_obj.out_of_sample
    ret_strategy, ret_buy_hold, trade_list = _cash_account(
        prices_df, *_threshold_signal_lists(indicator_list, *levels_tuple), split
    )
    assert oos_obj.start_date == prices_df["date"].iloc[split]
    assert oos_obj.ret_strategy == _approx(ret_strategy)
    assert oos_obj.ret_buy_hold == _approx(ret_buy_hold)
    assert oos_obj.n_trade == len(trade_list) // 2
    if levels_tuple == (100, 101):
        #: always buy: the signal of the last training close trades on the first day
        assert trade_list[0][0] == oos_obj.start_date
        assert oos_obj.ret_strategy == _approx(oos_obj.ret_buy_hold)


RET_PARAMS_LIST = [
    [(-0.5, Frequency.SETTIMANALE), (0.5, Frequency.SETTIMANALE)],
    [(0.5, Frequency.GIORNALIERA), (-0.5, Frequency.MENSILE)],
    [(100.0, Frequency.GIORNALIERA), (100.0, Frequency.GIORNALIERA)],
]


@pytest.mark.parametrize("split", SPLIT_LIST)
@pytest.mark.parametrize("params_list", RET_PARAMS_LIST)
def test_ret_out_of_sample_vs_reference(params_list, split):
    prices_df = make_prices_df(400)
    (buy_level, freq_buy), (sell_level, freq_sell) = params_list
    close_list = prices_df["close"].tolist()
    prev_list_list = [
        [
            math.nan,
            *ref_zscore(ref_period_returns(close_list, ref_window(frequency)))[:-1],
        ]
        for frequency in (freq_buy, freq_sell)
    ]
    ret_strategy, ret_buy_hold, trade_list = _cash_account(
        prices_df,
        [z < buy_level for z in prev_list_list[0]],
        [z > sell_level for z in prev_list_list[1]],
        split,
    )
    oos_obj = compute_trades_and_performance_distribution_analysis(
        prices_df, params_list, oos_start_date=prices_df["date"].iloc[split]
    ).out_of_sample
    assert oos_obj.ret_strategy == _approx(ret_strategy)
    assert oos_obj.ret_buy_hold == _approx(ret_buy_hold)
    assert oos_obj.n_trade == len(trade_list) // 2


@pytest.mark.parametrize("seed", [2, 5, 8])
@pytest.mark.parametrize("split", [200, 630, 899])
def test_elliott_out_of_sample_vs_reference(seed, split):
    prices_df = make_prices_df(900, seed=seed)
    event_df = ew.compute_wave_events(prices_df, 3, "daily")
    active_array = ew._active_event_matrix(event_df, np.array([0.2, 0.0]))[:, 0]
    active_array &= event_df["row"].to_numpy() >= split - 1
    operation_list = _reference_position_trades(event_df, active_array)
    buy_row_set = {row for op, row in operation_list if op == "buy"}
    sell_row_set = {row for op, row in operation_list if op == "sell"}
    ret_strategy, ret_buy_hold, trade_list = _cash_account(
        prices_df,
        [t in buy_row_set for t in range(900)],
        [t in sell_row_set for t in range(900)],
        split,
    )
    assert len(trade_list) == len(operation_list)
    oos_obj = ew.compute_out_of_sample(
        prices_df, (3, 0.2, 0.0, "daily"), prices_df["date"].iloc[split]
    )
    assert oos_obj.ret_strategy == _approx(ret_strategy)
    assert oos_obj.ret_buy_hold == _approx(ret_buy_hold)
    assert oos_obj.n_trade == len(trade_list) // 2


def _all_out_of_sample(prices_df, oos_start_date) -> dict:
    return {
        "RSI": compute_trades_and_performance(
            prices_df,
            TechnicalAnalysis(prices_df).compute_rsi(14),
            45,
            55,
            oos_start_date=oos_start_date,
        ).out_of_sample,
        "RET": compute_trades_and_performance_distribution_analysis(
            prices_df, RET_PARAMS_LIST[0], oos_start_date=oos_start_date
        ).out_of_sample,
        "EW": ew.compute_out_of_sample(
            prices_df, (3, 0.0, 0.0, "daily"), oos_start_date
        ),
    }


@pytest.mark.parametrize("date_type", ["date", "datetime", "timestamp"])
def test_start_on_non_trading_day_uses_next_session(date_type):
    """5 sessions a week: a Saturday start equals the following Monday."""
    prices_df = make_prices_df(700)
    prices_df["date"] = [ts.date() for ts in pd.bdate_range("2015-01-01", periods=700)]
    row = next(i for i in range(450, 460) if prices_df["date"].iloc[i].weekday() == 0)
    saturday = prices_df["date"].iloc[row] - timedelta(days=2)
    start = {
        "date": saturday,
        "datetime": datetime.combine(saturday, datetime.min.time()),
        "timestamp": pd.Timestamp(saturday),
    }[date_type]
    result_dict = _all_out_of_sample(prices_df, start)
    monday_dict = _all_out_of_sample(prices_df, prices_df["date"].iloc[row])
    for name, oos_obj in result_dict.items():
        assert type(oos_obj.start_date) is date
        assert (oos_obj.ret_strategy, oos_obj.ret_buy_hold, oos_obj.n_trade) == (
            monday_dict[name].ret_strategy,
            monday_dict[name].ret_buy_hold,
            monday_dict[name].n_trade,
        )


@pytest.mark.parametrize("strategy", ["RSI", "RET", "EW"])
def test_start_after_the_last_price(strategy):
    """Saved start later than the available prices (e.g. Yahoo returns less
    history): no out-of-sample result, but the strategy is still computed."""
    prices_df = make_prices_df(400)
    start = prices_df["date"].iloc[-1] + timedelta(days=1)
    if strategy == "RSI":
        performance_obj = compute_trades_and_performance(
            prices_df,
            TechnicalAnalysis(prices_df).compute_rsi(14),
            45,
            55,
            oos_start_date=start,
        )
        assert performance_obj.trade_list and performance_obj.out_of_sample is None
    elif strategy == "RET":
        performance_obj = compute_trades_and_performance_distribution_analysis(
            prices_df, RET_PARAMS_LIST[0], oos_start_date=start
        )
        assert performance_obj.trade_list and performance_obj.out_of_sample is None
    else:
        assert (
            ew.compute_out_of_sample(prices_df, (3, 0.0, 0.0, "daily"), start) is None
        )


def test_no_start_date_no_out_of_sample():
    prices_df = make_prices_df(400)
    assert (
        compute_trades_and_performance(
            prices_df, TechnicalAnalysis(prices_df).compute_rsi(14), 45, 55
        ).out_of_sample
        is None
    )
    assert (
        compute_trades_and_performance_distribution_analysis(
            prices_df, RET_PARAMS_LIST[0]
        ).out_of_sample
        is None
    )


def test_out_of_sample_record():
    oos_obj = OutOfSamplePerformance(date(2026, 1, 2), 0.1, 0.2, 3)
    assert out_of_sample_record({"RSI": oos_obj, "MFI": None}) == {
        "oosStartDate": date(2026, 1, 2),
        "retBuyHoldOOS": 0.2,
        "retStrategyOOSRSI": 0.1,
        "nTradeOOSRSI": 3,
        "retStrategyOOSMFI": None,
        "nTradeOOSMFI": None,
    }


#########################
#### BackTesting ########
#########################
class _FakeCompany:
    ticker = "TEST"

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        return pd.DataFrame({"symbol": ["TEST"], "shortname": ["Test Co"]})


def _run_strategies(prices_df: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Records given to the gateway by the three full backtests."""
    gateway_obj = mock.create_autospec(Gateway, instance=True)
    backtesting_obj = BackTesting(
        company=_FakeCompany(),
        data_gateway=gateway_obj,
        prices_df=prices_df,
        progress_callback=lambda *args: None,
        message_callback=lambda message: None,
    )
    backtesting_obj.backtesting_rsi_mfi_strategy()
    backtesting_obj.backtesting_distribution_ret_strategy()
    backtesting_obj.backtesting_elliott_waves_strategy()
    return tuple(
        getattr(gateway_obj, name).call_args.args[0]
        for name in (
            "save_strategy_rsi_mfi_info",
            "save_strategy_ret_dist",
            "save_strategy_elliott_waves",
        )
    )


PARAMETER_NAME_LIST = [
    [
        "daysRSI",
        "buyLevelRSI",
        "sellLevelRSI",
        "daysMFI",
        "buyLevelMFI",
        "sellLevelMFI",
    ],
    ["buyLevel", "buyFrequency", "sellLevel", "sellFrequency"],
    [
        "window_peak_through",
        "percEndOfTargetWave2",
        "percEndOfTargetWave4",
        "horizonDistribution",
    ],
]


@pytest.fixture(scope="module")
def backtest_tuple():
    prices_df = make_prices_df(600, seed=4)
    return prices_df, _run_strategies(prices_df)


def test_parameters_ignore_the_last_30_percent(backtest_tuple):
    prices_df, record_dict_tuple = backtest_tuple
    changed_df = prices_df.copy()
    rng_obj = np.random.default_rng(99)
    factor_array = np.exp(np.cumsum(rng_obj.normal(0.01, 0.05, 180)))
    for name in ("open", "high", "low", "close", "adjclose"):
        changed_df.loc[420:, name] *= factor_array
    changed_df.loc[420:, "volume"] *= rng_obj.uniform(0.1, 10, 180)
    changed_tuple = _run_strategies(changed_df)
    for name_list, old_dict, new_dict in zip(
        PARAMETER_NAME_LIST, record_dict_tuple, changed_tuple, strict=True
    ):
        assert [old_dict[n] for n in name_list] == [new_dict[n] for n in name_list]
        assert old_dict["oosStartDate"] == new_dict["oosStartDate"]
        assert old_dict["retBuyHoldOOS"] != new_dict["retBuyHoldOOS"]


def test_parameters_do_depend_on_the_first_70_percent(backtest_tuple):
    """Guards the previous test: another training sample, other parameters."""
    _, record_dict_tuple = backtest_tuple
    other_tuple = _run_strategies(make_prices_df(600, seed=5))
    assert any(
        old_dict[name] != new_dict[name]
        for name_list, old_dict, new_dict in zip(
            PARAMETER_NAME_LIST, record_dict_tuple, other_tuple, strict=True
        )
        for name in name_list
    )


def test_saved_records_of_a_full_backtest(backtest_tuple):
    """Whole history with the chosen parameters; same start for every strategy."""
    prices_df, (rsi_mfi_dict, ret_dict, ew_dict) = backtest_tuple
    split_date = prices_df["date"].iloc[420]
    expected_buy_hold = prices_df["low"].iloc[-1] / (prices_df["high"].iloc[0] * 1.001)
    expected_oos = prices_df["low"].iloc[-1] / (prices_df["high"].iloc[420] * 1.001)
    for record_dict in (rsi_mfi_dict, ret_dict, ew_dict):
        assert record_dict["oosStartDate"] == split_date
        assert record_dict["retBuyHoldOOS"] == _approx(expected_oos - 1)
    for record_dict in (rsi_mfi_dict, ew_dict):
        assert record_dict["retBuyHold"] == _approx(expected_buy_hold - 1)
        assert record_dict["userId"] is None
    for indicator in ("RSI", "MFI"):
        indicator_list = (
            ref_indicator_series(
                prices_df, indicator.lower(), rsi_mfi_dict[f"days{indicator}"]
            )
            .reindex(prices_df.index)
            .tolist()
        )
        signal_tuple = _threshold_signal_lists(
            indicator_list,
            rsi_mfi_dict[f"buyLevel{indicator}"],
            rsi_mfi_dict[f"sellLevel{indicator}"],
        )
        ret_strategy, _, _ = _cash_account(prices_df, *signal_tuple)
        ret_oos, _, oos_trade_list = _cash_account(prices_df, *signal_tuple, 420)
        assert rsi_mfi_dict[f"maxStrategyRet{indicator}"] == _approx(ret_strategy)
        assert rsi_mfi_dict[f"retStrategyOOS{indicator}"] == _approx(ret_oos)
        assert rsi_mfi_dict[f"nTradeOOS{indicator}"] == len(oos_trade_list) // 2
    #: RET: a fraction, as on an update
    performance_obj = compute_trades_and_performance_distribution_analysis(
        prices_df,
        [
            (ret_dict["buyLevel"], Frequency[ret_dict["buyFrequency"]]),
            (ret_dict["sellLevel"], Frequency[ret_dict["sellFrequency"]]),
        ],
    )
    assert ret_dict["retStrategy"] == performance_obj.ret_strategy


def test_rsi_parameters_are_the_best_of_the_training_sample(backtest_tuple):
    prices_df, (rsi_mfi_dict, _, _) = backtest_tuple
    train_df = prices_df.iloc[:420]
    best = max(
        compute_rsi_mfi("rsi", 20, 54, train_df, days)["ret_strategy"].max()
        for days in range(14, 260, 3)
    )
    chosen_df = compute_rsi_mfi("rsi", 20, 54, train_df, rsi_mfi_dict["daysRSI"])
    chosen_df = chosen_df.loc[
        (chosen_df["buy_level"] == rsi_mfi_dict["buyLevelRSI"])
        & (chosen_df["sell_level"] == rsi_mfi_dict["sellLevelRSI"])
    ]
    assert chosen_df["ret_strategy"].iloc[0] == _approx(best)


#########################
#### Edge cases #########
#########################
@pytest.mark.parametrize("n", [100, 130])
def test_short_history(n):
    """Training sample shorter than the longest windows (260 sessions)."""
    for record_dict in _run_strategies(make_prices_df(n)):
        assert record_dict["oosStartDate"] is not None


def test_no_trades_in_the_training_sample():
    """Always growing prices: RSI and MFI at 100, never a buy on the first 70%."""
    prices_df = make_prices_df(300)
    close_array = 100 * np.cumprod(
        1 + np.random.default_rng(0).uniform(0.001, 0.004, 300)
    )
    close_array[210:] = close_array[209] * 0.99 ** np.arange(1, 91)
    prices_df["close"] = prices_df["adjclose"] = close_array
    prices_df["high"], prices_df["low"] = close_array * 1.001, close_array * 0.999
    rsi_mfi_dict, _, ew_dict = _run_strategies(prices_df)
    for record_dict, name in (
        (rsi_mfi_dict, "RSI"),
        (rsi_mfi_dict, "MFI"),
        (ew_dict, "EW"),
    ):
        assert math.isfinite(record_dict[f"retStrategyOOS{name}"])


def test_no_trades_out_of_sample():
    prices_df = make_prices_df(400)
    oos_obj = compute_trades_and_performance(
        prices_df,
        TechnicalAnalysis(prices_df).compute_rsi(14),
        -1,
        101,
        oos_start_date=prices_df["date"].iloc[280],
    ).out_of_sample
    assert (oos_obj.ret_strategy, oos_obj.n_trade) == (0.0, 0)


def test_position_open_at_the_split_is_not_inherited():
    """Bought before the split with a buy signal never repeated: flat after it."""
    prices_df = make_prices_df(60)
    indicator_df = pd.DataFrame({"RSI": np.full(60, 50.0)})
    indicator_df.loc[10, "RSI"] = 10.0
    indicator_df.loc[50, "RSI"] = 90.0
    performance_obj = compute_trades_and_performance(
        prices_df, indicator_df, 30, 70, oos_start_date=prices_df["date"].iloc[42]
    )
    row_list = [
        prices_df["date"].tolist().index(t[0]) for t in performance_obj.trade_list
    ]
    assert row_list == [11, 51]
    assert performance_obj.n_trade == 1
    assert performance_obj.out_of_sample.n_trade == 0
    assert performance_obj.out_of_sample.ret_strategy == 0.0


@pytest.mark.parametrize("row_list", [[100, 300], [280], [279]])
def test_nan_prices(row_list):
    """Missing rows (also at the split) are skipped by RSI and RET."""
    prices_df = make_prices_df(400)
    clean_df = prices_df.drop(index=row_list).reset_index(drop=True)
    start = prices_df["date"].iloc[280]
    prices_df.loc[row_list, ["open", "high", "low", "close", "volume"]] = np.nan
    rsi_list = [
        compute_trades_and_performance(
            df, TechnicalAnalysis(df).compute_rsi(14), 45, 55, oos_start_date=start
        ).out_of_sample
        for df in (prices_df, clean_df)
    ]
    ret_list = [
        compute_trades_and_performance_distribution_analysis(
            df, RET_PARAMS_LIST[0], oos_start_date=start
        ).out_of_sample
        for df in (prices_df, clean_df)
    ]
    assert rsi_list[0] == rsi_list[1]
    assert ret_list[0] == ret_list[1]


def test_duplicated_date_at_the_split_does_not_leak():
    """The first out-of-sample row has the date of the last training row: a
    training price must not be measured as out of sample."""
    prices_df = make_prices_df(400)
    prices_df.loc[280, "date"] = prices_df.loc[279, "date"]
    rsi_mfi_dict, _, _ = _run_strategies(prices_df)
    expected = prices_df["low"].iloc[-1] / (prices_df["high"].iloc[280] * 1.001) - 1
    assert rsi_mfi_dict["retBuyHoldOOS"] == _approx(expected)


def test_unique_sessions_keeps_the_last_row_of_each_date():
    prices_df = make_prices_df(6)
    assert unique_sessions(prices_df) is prices_df  # nothing to change
    prices_df["date"] = prices_df["date"].iloc[[0, 1, 1, 3, 5, 5]].to_numpy()
    result_df = unique_sessions(prices_df)
    expected_df = prices_df.iloc[[0, 2, 3, 5]].reset_index(drop=True)
    pd.testing.assert_frame_equal(result_df, expected_df)


@pytest.mark.parametrize("given", [True, False])
def test_backtesting_uses_one_row_per_date(given):
    """Prices given by the caller or downloaded by ``BackTesting``."""
    prices_df = make_prices_df(300)
    duplicated_df = pd.concat(
        [prices_df.iloc[:200], prices_df.iloc[199:]], ignore_index=True
    )
    duplicated_df.loc[199, ["high", "low", "close"]] *= 3  # superseded row
    company_obj = _FakeCompany()
    company_obj.get_historical_prices = lambda **kwargs: duplicated_df
    backtesting_obj = BackTesting(
        company=company_obj,
        data_gateway=mock.create_autospec(Gateway, instance=True),
        prices_df=duplicated_df if given else None,
    )
    pd.testing.assert_frame_equal(backtesting_obj.prices_analysis, prices_df)
    assert backtesting_obj.oos_start_date == prices_df["date"].iloc[210]
