"""returns_distribution vs an explicit-loop computation, and the chart helpers."""

import math
import statistics
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest
from matplotlib.figure import Figure

from market_valuation.chart import draw_returns_distribution, draw_strategy_ret_distr
from market_valuation.instrument import Frequency
from market_valuation.single_name.analysis_functions import (
    ReturnsDistribution,
    ReturnStats,
    returns_distribution,
)
from market_valuation.single_name.utils import (
    compute_trades_and_performance_distribution_analysis,
)

from .conftest import make_prices_df


def _hand_stats(close_list: list[float], window: int) -> dict:
    """C_t / C_{t-w} - 1 for every t with both prices finite."""
    ret_list = []
    for t in range(window, len(close_list)):
        current, previous = close_list[t], close_list[t - window]
        if math.isfinite(current) and math.isfinite(previous):
            ret_list.append(current / previous - 1)
    mean = statistics.fmean(ret_list)
    std = statistics.stdev(ret_list)  # sample std, ddof = 1
    normal_obj = NormalDist(mean, std)
    return {
        "mean": mean,
        "std": std,
        "lower_90": normal_obj.inv_cdf(0.05),
        "upper_90": normal_obj.inv_cdf(0.95),
        "n": len(ret_list),
    }


def _assert_stats(stats_obj: ReturnStats, close_list: list[float], window: int):
    expected_dict = _hand_stats(close_list, window)
    assert stats_obj.window == window
    assert stats_obj.mean == pytest.approx(expected_dict["mean"], rel=1e-10)
    assert stats_obj.std == pytest.approx(expected_dict["std"], rel=1e-10)
    assert stats_obj.lower_90 == pytest.approx(expected_dict["lower_90"], rel=1e-9)
    assert stats_obj.upper_90 == pytest.approx(expected_dict["upper_90"], rel=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_returns_distribution_matches_hand_computation(seed):
    close_series = make_prices_df(800, seed=seed)["close"]
    close_list = close_series.tolist()
    distribution_obj = returns_distribution(close_series)
    assert isinstance(distribution_obj, ReturnsDistribution)
    _assert_stats(distribution_obj.daily, close_list, 1)
    _assert_stats(distribution_obj.weekly, close_list, 5)
    _assert_stats(distribution_obj.monthly, close_list, 21)
    assert distribution_obj.annual_volatility == pytest.approx(
        _hand_stats(close_list, 21)["std"] * math.sqrt(12), rel=1e-10
    )


def test_windows_follow_project_conventions():
    distribution_obj = returns_distribution(make_prices_df(300)["close"])
    assert (
        distribution_obj.daily.window,
        distribution_obj.weekly.window,
        distribution_obj.monthly.window,
    ) == (1, 5, 21)
    assert Frequency.MENSILE.value == 12


def test_return_direction_is_forward():
    """Steadily rising prices give positive returns (not C_{t-w}/C_t - 1)."""
    close_series = pd.Series(100 * 1.01 ** np.arange(200))
    distribution_obj = returns_distribution(close_series)
    assert distribution_obj.daily.mean == pytest.approx(0.01, rel=1e-9)
    assert distribution_obj.weekly.mean == pytest.approx(1.01**5 - 1, rel=1e-9)
    assert distribution_obj.monthly.mean == pytest.approx(1.01**21 - 1, rel=1e-9)


def test_returns_distribution_skips_missing_prices():
    prices_df = make_prices_df(400)
    prices_df.loc[[50, 51, 200], "close"] = np.nan
    close_list = prices_df["close"].tolist()
    distribution_obj = returns_distribution(prices_df["close"])
    _assert_stats(distribution_obj.daily, close_list, 1)
    _assert_stats(distribution_obj.monthly, close_list, 21)


def test_returns_distribution_ignores_index():
    close_series = make_prices_df(300)["close"]
    shifted_series = close_series.copy()
    shifted_series.index = shifted_series.index + 1000
    assert returns_distribution(shifted_series) == returns_distribution(close_series)


def test_returns_distribution_too_short_is_nan():
    distribution_obj = returns_distribution(pd.Series([100.0, 101.0, 102.0]))
    assert distribution_obj.daily.mean == pytest.approx(0.01 / 2 + 1 / 101 / 2)
    assert math.isnan(distribution_obj.monthly.mean)
    assert math.isnan(distribution_obj.monthly.std)
    assert math.isnan(distribution_obj.annual_volatility)


def test_draw_returns_distribution_returns_figure():
    distribution_obj = returns_distribution(make_prices_df(400)["close"])
    fig_obj = draw_returns_distribution(distribution_obj)
    assert isinstance(fig_obj, Figure)
    line_list = fig_obj.axes[0].get_lines()
    assert len(line_list) == 3
    #: each curve is centred on its mean, +/- 3 std
    for line_obj, stats_obj in zip(
        line_list,
        (distribution_obj.daily, distribution_obj.weekly, distribution_obj.monthly),
    ):
        x_array = line_obj.get_xdata()
        assert x_array[0] == pytest.approx(stats_obj.mean - 3 * stats_obj.std)
        assert x_array[-1] == pytest.approx(stats_obj.mean + 3 * stats_obj.std)
    import matplotlib.pyplot as plt

    plt.close(fig_obj)


def test_draw_strategy_ret_distr_returns_plotly_figure():
    from market_valuation.instrument import Frequency

    prices_df = make_prices_df(400)
    performance_obj = compute_trades_and_performance_distribution_analysis(
        prices_df, [(-0.5, Frequency.SETTIMANALE), (0.5, Frequency.SETTIMANALE)]
    )
    fig_obj = draw_strategy_ret_distr(
        performance_obj.tech_indicator_df, performance_obj.trade_list, -0.5, 0.5
    )
    assert isinstance(fig_obj, go.Figure)
    assert len(fig_obj.data) > 0


def test_show_returns_distribution_writes_summary(monkeypatch):
    import matplotlib.pyplot as plt

    from market_valuation.pages import utils as pages_utils

    written_list: list[str] = []
    figure_list: list = []
    monkeypatch.setattr(pages_utils.st, "write", lambda text: written_list.append(text))
    monkeypatch.setattr(pages_utils.st, "pyplot", lambda fig: figure_list.append(fig))
    prices_df = make_prices_df(400)
    pages_utils.show_returns_distribution(prices_df)
    distribution_obj = returns_distribution(prices_df["close"])
    assert len(figure_list) == 1 and isinstance(figure_list[0], Figure)
    annual_text = f"{round(distribution_obj.annual_volatility * 100, 2)}%"
    assert any(annual_text in text and "annua" in text for text in written_list)
    interval_list = [text for text in written_list if "90%" in text]
    assert len(interval_list) == 3
    lower_text = f"{round(distribution_obj.monthly.lower_90 * 100, 2)}%"
    assert lower_text in interval_list[2]
    plt.close(figure_list[0])
