from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from market_valuation.single_name.elliot_waves import (
    ElliottWavePerformance,
    ElliottWavePredictor,
    compute_elliott_waves,
)


@pytest.fixture
def sample_data():
    data = {
        "date": pd.date_range(start="2020-01-01", periods=100, freq="D"),
        "open": pd.Series(range(100)),
        "high": pd.Series(range(1, 101)),
        "low": pd.Series(range(100)),
        "close": pd.Series(range(1, 101)),
    }
    return pd.DataFrame(data)


def _random_walk_df(n: int = 800, seed: int = 3) -> pd.DataFrame:
    """Synthetic prices (no network): geometric random walk."""
    rng_obj = np.random.default_rng(seed)
    close_array = 100 * np.exp(np.cumsum(rng_obj.normal(0.0003, 0.015, n)))
    return pd.DataFrame(
        {
            "date": [date(2015, 1, 1) + timedelta(days=i) for i in range(n)],
            "open": close_array,
            "high": close_array * 1.005,
            "low": close_array * 0.995,
            "close": close_array,
        }
    )


def test_elliott_wave_predictor_initialization(sample_data):
    predictor = ElliottWavePredictor(ticker="TEST", prices_df=sample_data)
    assert predictor.ticker == "TEST"
    assert not predictor.maxima
    assert not predictor.minima
    assert predictor.prices_df.equals(sample_data)


def test_find_extrema_monotone(sample_data):
    """A monotone series has no strict local extrema."""
    predictor = ElliottWavePredictor(ticker="TEST", prices_df=sample_data)
    predictor.find_extrema(window_peak_through=5)
    assert predictor.maxima == [] and predictor.minima == []


def test_find_extrema_zigzag():
    close_array = np.interp(np.arange(61), [0, 10, 20, 30, 40, 60], [1, 5, 2, 6, 3, 9])
    prices_df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=61, freq="D"),
            "high": close_array,
            "low": close_array,
            "close": close_array,
        }
    )
    predictor = ElliottWavePredictor(ticker="TEST", prices_df=prices_df)
    predictor.find_extrema(window_peak_through=5)
    assert predictor.maxima == [10, 30]
    assert predictor.minima == [20, 40]
    assert predictor.extrema_indexes == [10, 20, 30, 40]


def test_compute_elliott_waves():
    historic_prices_df = _random_walk_df()
    result_df, trade_list = compute_elliott_waves(
        ticker="TEST",
        prices_df=historic_prices_df,
        combinations=[30, 0.5, 0.5, "daily"],
    )
    assert len(result_df) == 1
    assert result_df["n_trade"].iloc[0] == len(trade_list) // 2


def test_compute_pl():
    historic_prices_df = _random_walk_df(seed=5)
    elliott = ElliottWavePredictor("TEST", prices_df=historic_prices_df)
    performance_obj = elliott.compute_pl(
        window_peak_through=5,
        perc_end_of_target_wave_2=0.0,
        perc_end_of_target_wave_4=0.0,
        horizon_distribution="daily",
    )
    assert isinstance(performance_obj, ElliottWavePerformance)
    assert isinstance(performance_obj.ret_buy_hold, float)
    assert isinstance(performance_obj.ret_strategy, float)
    assert isinstance(performance_obj.mean_days, float)
    assert isinstance(performance_obj.mean_ret, float)
    assert isinstance(performance_obj.last_trade_date, date)
    assert isinstance(performance_obj.n_trade, int)
    assert isinstance(performance_obj.suggestion, str)
    assert performance_obj.n_trade > 0


def test_compute_pl_types_without_closed_trades():
    """mean_days / mean_ret are declared float also with no closed trade
    (thresholds above 1: no buy is ever active)."""
    performance_obj = ElliottWavePredictor(
        "TEST", prices_df=_random_walk_df(seed=7)
    ).compute_pl(5, 1.1, 1.1, "daily")
    assert performance_obj.n_trade == 0
    assert isinstance(performance_obj.mean_days, float)
    assert isinstance(performance_obj.mean_ret, float)


def test_update_with_new_price(sample_data):
    predictor = ElliottWavePredictor(ticker="TEST", prices_df=sample_data)
    new_data = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-04-10")],
            "open": [101],
            "high": [102],
            "low": [100],
            "close": [101],
        }
    )
    predictor.update_with_new_price(new_data_df=new_data)
    assert len(predictor.prices_df) == 101
    assert predictor.prices_df.index.tolist() == list(range(101))
