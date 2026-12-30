"""Vectorized kernels for technical indicators and threshold backtests.

All functions take and return plain numpy arrays so they can be reused by
the streamlit pages, the CLI and the batch process.

Conventions (shared with the rest of the package):
- the signal observed at the close of day t-1 is executed on day t;
- entries are filled at the day's ``high`` and exits at the day's ``low``
  (conservative execution);
- buy & hold is measured from the first ``high`` to the last ``low``;
- every executed operation costs ``cost_rate`` of its value: a buy is paid
  ``high * (1 + cost_rate)``, a sell collects ``low * (1 - cost_rate)``. An
  open position (buy & hold included) has paid only its entry.

The kernels have no cost by default: the callers pass ``TRANSACTION_COST_RATE``.
"""

from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

# Trading sessions in a year (NYSE / Borsa Italiana average)
TRADING_DAYS_PER_YEAR = 252
#: Cost of every buy and sell, as a fraction of its value (0.1%)
TRANSACTION_COST_RATE = 0.001
#: Share of the price history used to choose the parameters; the rest (out of
# sample) only measures them
TRAIN_FRACTION = 0.7


#########################
#### Indicators #########
#########################
def rsi(
    close_array: np.ndarray,
    n: int,
    method: Literal["wilder", "sma"] = "wilder",
) -> np.ndarray:
    """Relative Strength Index (Wilder, 1978).

    RSI_t = 100 - 100 / (1 + AvgGain_t / AvgLoss_t), with
    gain_t = max(C_t - C_{t-1}, 0) and loss_t = max(C_{t-1} - C_t, 0).

    - ``wilder``: the first average is the simple mean of the first n
      gains/losses, then AvgX_t = ((n - 1) * AvgX_{t-1} + X_t) / n.
    - ``sma``: Cutler's variant, simple mean of the last n gains/losses.

    Both averages are taken over all n periods (a period without a gain
    contributes 0 to the average gain).

    Returns an array aligned with ``close_array``; the first n values are NaN.
    """
    close_array = np.asarray(close_array, dtype=float)
    rsi_array = np.full(close_array.shape, np.nan)
    if n < 1 or close_array.size <= n:
        return rsi_array
    delta_array = np.diff(close_array)
    gain_array = np.clip(delta_array, 0, None)
    loss_array = np.clip(-delta_array, 0, None)
    if method == "wilder":
        alpha = 1.0 / n
        num_coeff_list, den_coeff_list = [alpha], [1.0, -(1.0 - alpha)]

        def _smooth(value_array: np.ndarray) -> np.ndarray:
            seed = value_array[:n].mean()
            rest_array, _ = lfilter(
                num_coeff_list,
                den_coeff_list,
                value_array[n:],
                zi=[(1.0 - alpha) * seed],
            )
            return np.concatenate(([seed], rest_array))

        avg_gain_array, avg_loss_array = _smooth(gain_array), _smooth(loss_array)
    elif method == "sma":
        avg_gain_array = sliding_window_view(gain_array, n).mean(axis=1)
        avg_loss_array = sliding_window_view(loss_array, n).mean(axis=1)
    else:
        raise ValueError(f"Unknown RSI method: {method}")
    rsi_array[n:] = _ratio_index(avg_gain_array, avg_loss_array)
    return rsi_array


def mfi(
    high_array: np.ndarray,
    low_array: np.ndarray,
    close_array: np.ndarray,
    volume_array: np.ndarray,
    n: int,
) -> np.ndarray:
    """Money Flow Index.

    TP_t = (H_t + L_t + C_t) / 3, raw money flow RMF_t = TP_t * V_t.
    RMF_t is positive when TP_t > TP_{t-1}, negative when TP_t < TP_{t-1}
    and ignored when TP_t == TP_{t-1}. Flows are summed over the last n
    periods and MFI = 100 - 100 / (1 + PosFlow / NegFlow).

    Returns an array aligned with the inputs; the first n values are NaN.
    """
    high_array, low_array, close_array, volume_array = (
        np.asarray(x_array, dtype=float)
        for x_array in (high_array, low_array, close_array, volume_array)
    )
    mfi_array = np.full(close_array.shape, np.nan)
    if n < 1 or close_array.size <= n:
        return mfi_array
    typical_price_array = (high_array + low_array + close_array) / 3.0
    money_flow_array = (typical_price_array * volume_array)[1:]
    delta_tp_array = np.diff(typical_price_array)
    pos_flow_array = np.where(delta_tp_array > 0, money_flow_array, 0.0)
    neg_flow_array = np.where(delta_tp_array < 0, money_flow_array, 0.0)
    pos_sum_array = sliding_window_view(pos_flow_array, n).sum(axis=1)
    neg_sum_array = sliding_window_view(neg_flow_array, n).sum(axis=1)
    mfi_array[n:] = _ratio_index(pos_sum_array, neg_sum_array)
    return mfi_array


def _ratio_index(up_array: np.ndarray, down_array: np.ndarray) -> np.ndarray:
    """100 - 100 / (1 + up/down) = 100 * up / (up + down).

    down == 0 -> 100, up == down == 0 (no movement) -> 50 (neutral).
    """
    total_array = up_array + down_array
    with np.errstate(invalid="ignore", divide="ignore"):
        index_array = 100.0 * up_array / total_array
    return np.where(total_array > 0, index_array, 50.0)


def period_returns(close_array: np.ndarray, window: int) -> np.ndarray:
    """Simple return over ``window`` sessions: C_t / C_{t-window} - 1."""
    close_array = np.asarray(close_array, dtype=float)
    return_array = np.full(close_array.shape, np.nan)
    if 0 < window < close_array.size:
        return_array[window:] = close_array[window:] / close_array[:-window] - 1.0
    return return_array


def expanding_zscore(value_array: np.ndarray) -> np.ndarray:
    """z_t = (x_t - mean(x_<t)) / std(x_<t), using only past observations.

    NaN values are skipped (they don't contribute to the statistics) and the
    standard deviation uses ddof=1. Uses pandas' online (Welford-type)
    expanding moments, numerically stable also for large means.
    """
    value_series = pd.Series(np.asarray(value_array, dtype=float))
    prev_series = value_series.shift(1)
    mean_series = prev_series.expanding(min_periods=2).mean()
    std_series = prev_series.expanding(min_periods=2).std(ddof=1)
    #: Degenerate distribution (all past values equal): z-score undefined -> NaN
    std_series = std_series.where(std_series > 1e-12 * (1.0 + mean_series.abs()))
    with np.errstate(invalid="ignore", divide="ignore"):
        zscore_array = ((value_series - mean_series) / std_series).to_numpy()
    return zscore_array


#########################
#### Trade simulation ###
#########################
def simulate_trades(
    is_buy_array: np.ndarray, is_sell_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Long-only, single position state machine.

    Starting flat, the first buy signal opens the position and the first
    sell signal after it closes it. Days flagged both buy and sell are
    ignored. Returns the indices of entries and exits; ``len(entry_array)``
    is ``len(exit_array)`` or ``len(exit_array) + 1`` (position still open).
    """
    is_buy_array = np.asarray(is_buy_array, dtype=bool)
    is_sell_array = np.asarray(is_sell_array, dtype=bool)
    event_array = np.flatnonzero(is_buy_array ^ is_sell_array)
    if event_array.size == 0:
        return event_array, event_array
    event_is_buy_array = is_buy_array[event_array]
    # Keep only the state changes (first buy of a run of buys, etc.)
    keep_array = np.empty(event_array.size, dtype=bool)
    keep_array[0] = True
    keep_array[1:] = event_is_buy_array[1:] != event_is_buy_array[:-1]
    event_array = event_array[keep_array]
    event_is_buy_array = event_is_buy_array[keep_array]
    # A sell while flat does nothing
    if not event_is_buy_array[0]:
        event_array = event_array[1:]
    return event_array[0::2], event_array[1::2]


def strategy_return(
    entry_array: np.ndarray,
    exit_array: np.ndarray,
    high_array: np.ndarray,
    low_array: np.ndarray,
    mark_to_market: bool = True,
    cost_rate: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compounded strategy return and per-trade returns of closed trades.

    If the position is still open at the end of the series and
    ``mark_to_market`` is True, it is valued at the last ``low`` (same
    convention as an exit and as the buy & hold benchmark). Returns are net
    of ``cost_rate`` on each executed operation (see the module doc).
    """
    trade_ret_array = (
        low_array[exit_array]
        * (1.0 - cost_rate)
        / (high_array[entry_array[: exit_array.size]] * (1.0 + cost_rate))
        - 1.0
    )
    growth = np.prod(1.0 + trade_ret_array)
    if mark_to_market and entry_array.size > exit_array.size:
        growth *= low_array[-1] / (high_array[entry_array[-1]] * (1.0 + cost_rate))
    return float(growth - 1.0), trade_ret_array


def buy_hold_return(
    high_array: np.ndarray, low_array: np.ndarray, cost_rate: float = 0.0
) -> float:
    """Buy at the first ``high`` (paying the cost), valued at the last ``low``."""
    if len(high_array) == 0:
        return float("nan")
    return float(low_array[-1] / (high_array[0] * (1.0 + cost_rate)) - 1.0)


def train_size(n_rows: int, train_fraction: float = TRAIN_FRACTION) -> int:
    """Rows used to choose the parameters: the out-of-sample starts there."""
    if not 0 < train_fraction < 1:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    return int(n_rows * train_fraction)


def _previous(value_array: np.ndarray) -> np.ndarray:
    """Value of the previous day (NaN on the first day)."""
    prev_array = np.empty_like(value_array, dtype=float)
    prev_array[0] = np.nan
    prev_array[1:] = value_array[:-1]
    return prev_array


def threshold_signals(
    indicator_array: np.ndarray, buy_level: float, sell_level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Buy on day t if indicator_{t-1} < buy_level, sell if > sell_level."""
    prev_array = _previous(indicator_array)
    with np.errstate(invalid="ignore"):
        return prev_array < buy_level, prev_array > sell_level


def grid_threshold_backtest(
    indicator_array: np.ndarray,
    high_array: np.ndarray,
    low_array: np.ndarray,
    buy_level_array: np.ndarray,
    sell_level_array: np.ndarray,
    mark_to_market: bool = True,
    cost_rate: float = 0.0,
) -> np.ndarray:
    """Strategy return for each (buy_level, sell_level) pair.

    Returns an array of shape (len(buy_level_array), len(sell_level_array)).
    """
    prev_array = _previous(indicator_array)
    result_array = np.empty((len(buy_level_array), len(sell_level_array)))
    with np.errstate(invalid="ignore"):
        buy_signal_list = [prev_array < level for level in buy_level_array]
        sell_signal_list = [prev_array > level for level in sell_level_array]
    for i, is_buy_array in enumerate(buy_signal_list):
        for j, is_sell_array in enumerate(sell_signal_list):
            entry_array, exit_array = simulate_trades(is_buy_array, is_sell_array)
            result_array[i, j], _ = strategy_return(
                entry_array,
                exit_array,
                high_array,
                low_array,
                mark_to_market,
                cost_rate,
            )
    return result_array
