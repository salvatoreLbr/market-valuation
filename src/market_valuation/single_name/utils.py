from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from market_valuation.instrument import Frequency
from market_valuation.single_name.analysis_functions import (
    PLStrategy,
    RetDistributionBacktest,
    _as_date,
    compute_entry_exit_level_rsi_mfi,
)
from market_valuation.single_name.backtest_engine import TRANSACTION_COST_RATE


@dataclass
class OutOfSamplePerformance:
    """Result on the prices not used to choose the parameters, starting flat."""

    start_date: date
    ret_strategy: float
    ret_buy_hold: float
    #: Closed trades
    n_trade: int


def _trade_stats(
    trade_list: list, cost_rate: float = TRANSACTION_COST_RATE
) -> tuple[list, float, list, float]:
    """Net return and duration (days) of each closed trade, plus their means."""
    ret_list, days_list = [], []
    price_buy = date_buy = None
    for trade_date, operation, price in trade_list:
        if operation == "buy":
            price_buy, date_buy = price, trade_date
        elif operation == "sell" and price_buy is not None:
            ret_list.append(price * (1 - cost_rate) / (price_buy * (1 + cost_rate)) - 1)
            days_list.append((trade_date - date_buy).days)
    mean_ret = float(np.mean(ret_list)) if ret_list else 0
    mean_days = float(np.mean(days_list)) if days_list else 0
    return ret_list, mean_ret, days_list, mean_days


@dataclass
class IndicatorPerformance:
    """Trades and statistics of an RSI/MFI threshold strategy."""

    trade_list: list[tuple[date, str, float]]
    n_trade: int
    #: Most recent value of the indicator (NaN if not available)
    last_value: float
    last_trade_date: date | None
    suggestion: str
    #: Return and duration (days) of each closed trade, and their means
    ret_list: list[float]
    mean_ret: float
    days_list: list[int]
    mean_days: float
    #: Total return of the strategy (whole history)
    ret_strategy: float
    out_of_sample: OutOfSamplePerformance | None = None


@dataclass
class RetDistributionPerformance:
    """Trades and statistics of the returns-distribution strategy."""

    #: Detail on the common sample (z-scores and levels, for charts)
    tech_indicator_df: pd.DataFrame
    trade_list: list[tuple[date, str, float]]
    n_trades: int
    last_trade_type: str | None
    last_trade_date: date | None
    last_trade_price: float | None
    ret_list: list[float]
    mean_ret: float
    days_list: list[int]
    mean_days: float
    ret_strategy: float
    ret_buy_hold: float
    out_of_sample: OutOfSamplePerformance | None = None


def unique_sessions(prices_df: pd.DataFrame) -> pd.DataFrame:
    """One row per date, keeping the most recent one: the out-of-sample period
    is selected by date."""
    is_duplicated_series = prices_df["date"].duplicated(keep="last")
    if not is_duplicated_series.any():
        return prices_df
    return prices_df.loc[~is_duplicated_series].reset_index(drop=True)


def compute_trades_and_performance(
    prices_analysis: pd.DataFrame,
    mfi_rsi_results_df: pd.DataFrame,
    buy_level: float,
    sell_level: float,
    oos_start_date: date | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> IndicatorPerformance:
    """Trades and statistics on the whole history, plus the performance from
    ``oos_start_date`` (the indicator still uses the previous prices)."""
    tech_indicator_df = prices_analysis.join(mfi_rsi_results_df)
    tech_indicator_df = tech_indicator_df.dropna().reset_index(drop=True)
    tech_indicator_df["buy_level"] = buy_level
    tech_indicator_df["sell_level"] = sell_level
    col = mfi_rsi_results_df.columns[0]
    tech_indicator_df = compute_entry_exit_level_rsi_mfi(tech_indicator_df, col)
    #: Compute profit/loss trading strategy with rsi
    _, ret_rsi_mfi_strategy, trade_rsi_mfi_list = PLStrategy(
        tech_indicator_df, cost_rate=cost_rate
    ).compute_pl()
    out_of_sample_obj = None
    if oos_start_date is not None:
        #: The signals are already shifted: the first out-of-sample day trades
        # on the last close of the training sample
        oos_start_date = _as_date(oos_start_date)
        is_oos_list = [_as_date(x) >= oos_start_date for x in tech_indicator_df["date"]]
        oos_df = tech_indicator_df.loc[is_oos_list].reset_index(drop=True)
        if not oos_df.empty:
            ret_buy_hold, ret_strategy, trade_list = PLStrategy(
                oos_df, cost_rate=cost_rate
            ).compute_pl()
            out_of_sample_obj = OutOfSamplePerformance(
                start_date=oos_start_date,
                ret_strategy=ret_strategy,
                ret_buy_hold=ret_buy_hold,
                n_trade=len(trade_list) // 2,
            )
    #: Most recent value of the indicator
    last_mfi_rsi = (
        mfi_rsi_results_df.sort_index().iloc[-1, 0]
        if not mfi_rsi_results_df.empty
        else np.nan
    )
    in_position = bool(trade_rsi_mfi_list) and trade_rsi_mfi_list[-1][1] == "buy"
    last_trade_date_mfi_rsi = trade_rsi_mfi_list[-1][0] if trade_rsi_mfi_list else None
    if (last_mfi_rsi < buy_level) and not in_position:
        suggestion_mfi_rsi = "buy"
    elif (last_mfi_rsi > sell_level) and in_position:
        suggestion_mfi_rsi = "sell"
    elif in_position:
        suggestion_mfi_rsi = "buy"
    else:
        suggestion_mfi_rsi = "no trade"
    #: Statistics on closed trades
    n_trade = int(np.floor(len(trade_rsi_mfi_list) / 2))
    ret_rsi_mfi_list, mean_ret_rsi_mfi, days_trade_rsi_mfi_list, mean_days_rsi_mfi = (
        _trade_stats(trade_rsi_mfi_list, cost_rate)
    )

    return IndicatorPerformance(
        trade_list=trade_rsi_mfi_list,
        n_trade=n_trade,
        last_value=last_mfi_rsi,
        last_trade_date=last_trade_date_mfi_rsi,
        suggestion=suggestion_mfi_rsi,
        ret_list=ret_rsi_mfi_list,
        mean_ret=mean_ret_rsi_mfi,
        days_list=days_trade_rsi_mfi_list,
        mean_days=mean_days_rsi_mfi,
        ret_strategy=ret_rsi_mfi_strategy,
        out_of_sample=out_of_sample_obj,
    )


def compute_trades_and_performance_distribution_analysis(
    prices_analysis: pd.DataFrame,
    params: list[tuple[int, Frequency]],
    oos_start_date: date | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> RetDistributionPerformance:
    buy_level, freq_buy = params[0]
    sell_level, freq_sell = params[1]
    engine_obj = RetDistributionBacktest(prices_analysis, cost_rate)
    result_dict = engine_obj.run(buy_level, freq_buy, sell_level, freq_sell)
    trade_list = engine_obj.trade_list(result_dict)

    out_of_sample_obj = None
    #: Yahoo may return fewer prices than when the parameters were chosen
    if (
        oos_start_date is not None
        and _as_date(oos_start_date) <= engine_obj.date_array[-1]
    ):
        oos_result_dict = engine_obj.run(
            buy_level, freq_buy, sell_level, freq_sell, start_date=oos_start_date
        )
        out_of_sample_obj = OutOfSamplePerformance(
            start_date=_as_date(oos_start_date),
            ret_strategy=oos_result_dict["ret_strategy"],
            ret_buy_hold=oos_result_dict["ret_buy_hold"],
            n_trade=len(oos_result_dict["exit_array"]),
        )

    #: Detail dataframe on the common sample (for inspection / charts)
    start = result_dict["start"]
    tech_indicator_df = engine_obj.prices_df.iloc[start:].reset_index(drop=True).copy()
    tech_indicator_df["date"] = engine_obj.date_array[start:]
    tech_indicator_df["coeff_norm_buy"] = engine_obj.zscore(freq_buy)[start:]
    tech_indicator_df["coeff_norm_sell"] = engine_obj.zscore(freq_sell)[start:]
    tech_indicator_df["buy_level"] = buy_level
    tech_indicator_df["sell_level"] = sell_level

    if trade_list:
        n_trades = len(trade_list) // 2
        last_trade_date, last_trade_type, last_trade_price = trade_list[-1]
    else:
        n_trades = 0
        last_trade_date = last_trade_type = last_trade_price = None
    (
        ret_strategy_list,
        mean_ret_strategy,
        days_trade_strategy_list,
        mean_days_strategy,
    ) = _trade_stats(trade_list, cost_rate)

    return RetDistributionPerformance(
        tech_indicator_df=tech_indicator_df,
        trade_list=trade_list,
        n_trades=n_trades,
        last_trade_type=last_trade_type,
        last_trade_date=last_trade_date,
        last_trade_price=last_trade_price,
        ret_list=ret_strategy_list,
        mean_ret=mean_ret_strategy,
        days_list=days_trade_strategy_list,
        mean_days=mean_days_strategy,
        ret_strategy=result_dict["ret_strategy"],
        ret_buy_hold=result_dict["ret_buy_hold"],
        out_of_sample=out_of_sample_obj,
    )
