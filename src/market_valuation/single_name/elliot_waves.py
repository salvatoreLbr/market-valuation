"""Elliott waves strategy: impulse counts, target probabilities, backtest.

Pivots (no look-ahead):
- a local extremum at row ``m`` found with ``argrelextrema(order=window)``
  needs the closes up to ``m + window``: it is *confirmed* at the close of
  ``m + window`` (extrema confirmed after the last row are ignored);
- extrema closer than ``window`` rows to the start are ignored (partial
  window);
- the confirmed extrema are processed in order, as a trader would do in
  real time, into an alternating trough/peak pivot sequence: an extremum
  of the same type as the last pivot replaces it if it is more extreme
  (higher peak, lower trough), otherwise it is ignored;
- every time the last pivot changes, the impulse count ending there is
  evaluated with the pivots known at that moment.

Impulse count ``P0`` (trough) .. ``P5`` (peak) and the Elliott rules used:
- wave 2 does not retrace beyond the start of wave 1: ``P0 < P2 < P1``;
- wave 3 goes beyond the end of wave 1: ``P3 > P1``;
- wave 4 does not overlap wave 1: ``P1 < P4 < P3``;
- wave 5 goes beyond the end of wave 3: ``P5 > P3``;
- wave 3 is never the shortest of waves 1, 3 and 5.

Signals, known at the close of the confirmation row ``r`` of the last
pivot and executed on the next session (buy at the ``high``, sell at the
``low``):
- buy at the end of wave 2 (start of wave 3) if the probability of
  reaching the wave 3 target ``P2 + 1.618 * W1`` is >= the wave 2 threshold;
- buy at the end of wave 4 (start of wave 5) if the probability of
  reaching the wave 5 target ``P4 + min(W1, W3)`` (wave 5 = wave 1, capped
  at wave 3 so that wave 3 is not the shortest) is >= the wave 4 threshold;
- sell at the end of wave 5 (start of the correction), always;
- sell when the count of the open position ends: a close below ``P0``
  (wave 2 count) or ``P1`` (wave 4 count) before the next trough is
  confirmed, or, at that trough, a count that does not go on with the same
  pivots (e.g. wave 4 overlapping wave 1, no valid wave 5). The position
  follows the count of its latest active buy; exits of other counts are
  ignored.
Buying at the end of waves 3 and 5 (followed by the down waves 4 and A) has
no theoretical ground and is not done. A day with a sell signal blocks the
buys of that day: for this strategy the exit has priority (the end of an
impulse or its invalidation overrides a new count), unlike the generic rule
of ``simulate_trades`` (no trade).

Target probabilities: GBM from the close at ``r`` with the mean and the
sample std of the daily returns up to ``r``; the time span is the duration
of wave 1 in sessions (expected duration of the next impulse wave), the
horizon only sets the length of a step (daily 1, weekly 5, monthly 21,
yearly 252 sessions), i.e. how often the target is checked, not the time
span.
The probability is the share of paths whose maximum goes above the target
(1 if the close is already above it). The shocks are drawn step by step
with a fixed seed, so the probability of an event does not depend on the
other events (nor on prices after ``r``).

The pivots, the events and the Monte Carlo depend only on (window,
horizon): the grid search computes them once and evaluates every
threshold combination on the events only.
"""

import itertools
from dataclasses import dataclass
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from market_valuation.montecarlo_engine import DEFAULT_SEED
from market_valuation.progress import ProgressCallback, progress_updater
from market_valuation.single_name.analysis_functions import _as_date, _trade_list
from market_valuation.single_name.backtest_engine import (
    TRANSACTION_COST_RATE,
    buy_hold_return,
    strategy_return,
)
from market_valuation.single_name.utils import OutOfSamplePerformance, _trade_stats

#: Sessions in one step of the simulated horizon
HORIZON_SESSIONS_DICT = {"daily": 1, "weekly": 5, "monthly": 21, "yearly": 252}
#: Paths of the Monte Carlo simulation of the target probabilities
N_SIMULATIONS = 1000
#: Max floats in one Monte Carlo block (events x paths x steps)
MC_BLOCK_SIZE = 4_000_000
#: Pivots of an impulse count (P0 .. P5)
N_PIVOTS = 6
#: Fibonacci extension of wave 3 on wave 1
WAVE_3_EXTENSION = 1.618
#: wave -> (signal, chart color)
WAVE_SPEC_DICT = {
    "Wave 2": ("buy", "black"),
    "Wave 4": ("buy", "orange"),
    "Wave 5": ("sell", "red"),
    "Stop Wave 2": ("sell", "grey"),
    "Stop Wave 4": ("sell", "grey"),
}
EVENT_COLUMN_LIST = [
    "date",
    "row",
    "extremum_row",
    "wave",
    "signal",
    "color",
    "target_price",
    "probability",
    "event_id",
    "parent_id",
]


@dataclass
class ElliottWavePerformance:
    """Result of the Elliott waves strategy on one parameter combination."""

    ret_buy_hold: float
    ret_strategy: float
    trade_list: list[tuple[date, str, float]]
    #: Mean duration (days) and mean return of the closed trades
    mean_days: float
    mean_ret: float
    last_trade_date: date | None
    n_trade: int
    suggestion: str


def find_extrema_indexes(close_array: np.ndarray, window: int) -> np.ndarray:
    """Sorted rows of the local maxima and minima of the closes."""
    maxima_array = argrelextrema(close_array, np.greater, order=window)[0]
    minima_array = argrelextrema(close_array, np.less, order=window)[0]
    return np.union1d(maxima_array, minima_array)


def _pivot_snapshots(
    close_array: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternating pivots as known in real time (see module doc).

    One row per change of the last pivot: its confirmation row, whether it
    is a peak, and the rows of the last ``N_PIVOTS`` pivots (-1 when
    missing, last column = last pivot). The loop runs over the extrema
    (a few hundred), not over the prices: the merge is path dependent.
    """
    n_rows = len(close_array)
    maxima_array = argrelextrema(close_array, np.greater, order=window)[0]
    minima_array = argrelextrema(close_array, np.less, order=window)[0]
    extrema_array = np.union1d(maxima_array, minima_array)
    #: Full window on both sides (argrelextrema clips at the edges)
    extrema_array = extrema_array[
        (extrema_array >= window) & (extrema_array + window <= n_rows - 1)
    ]
    is_peak_extremum_array = np.isin(extrema_array, maxima_array)
    pivot_list: list[int] = []
    last_is_peak = False
    confirm_list, is_peak_list, snapshot_list = [], [], []
    for row, is_peak in zip(
        extrema_array.tolist(), is_peak_extremum_array.tolist(), strict=True
    ):
        if pivot_list and is_peak == last_is_peak:
            last_close = close_array[pivot_list[-1]]
            if (
                (close_array[row] > last_close)
                if is_peak
                else (close_array[row] < last_close)
            ):
                pivot_list[-1] = row
            else:
                continue
        else:
            pivot_list.append(row)
            last_is_peak = is_peak
        tail_list = pivot_list[-N_PIVOTS:]
        confirm_list.append(row + window)
        is_peak_list.append(is_peak)
        snapshot_list.append([-1] * (N_PIVOTS - len(tail_list)) + tail_list)
    return (
        np.array(confirm_list, dtype=int),
        np.array(is_peak_list, dtype=bool),
        np.array(snapshot_list, dtype=int).reshape(-1, N_PIVOTS),
    )


def _target_reach_probability(
    close_array: np.ndarray,
    row_array: np.ndarray,
    target_array: np.ndarray,
    span_array: np.ndarray,
    horizon_distribution: str,
) -> np.ndarray:
    """P(the close goes above the target within ``span`` sessions).

    GBM from the close at ``row`` with the mean and the sample std of the
    daily returns up to ``row`` (shifted by the first return for numerical
    stability), over exactly ``span`` sessions split in
    ``max(1, round(span / step))`` equal steps, ``step`` being
    ``HORIZON_SESSIONS_DICT[horizon]`` sessions. All the events share the same seeded
    shocks (common random numbers).
    """
    if horizon_distribution not in HORIZON_SESSIONS_DICT:
        raise Exception(" horizon_distribution not valid")
    step_sessions = HORIZON_SESSIONS_DICT[horizon_distribution]
    ret_array = close_array[1:] / close_array[:-1] - 1
    shifted_array = ret_array - ret_array[0]
    sum_array = np.concatenate([[0.0], np.cumsum(shifted_array)])
    sum_sq_array = np.concatenate([[0.0], np.cumsum(shifted_array**2)])
    #: Returns known at the close of row r: ret_array[:r] (r values)
    n_ret_array = row_array.astype(float)
    shifted_mean_array = sum_array[row_array] / n_ret_array
    var_array = np.maximum(
        (sum_sq_array[row_array] - n_ret_array * shifted_mean_array**2)
        / np.maximum(n_ret_array - 1, 1),
        0,
    )
    mean_array = shifted_mean_array + ret_array[0]
    #: The time span is exactly ``span`` sessions, split in steps of about
    # ``step_sessions`` (at least one)
    span_array = np.maximum(np.asarray(span_array, dtype=float), 1.0)
    n_steps_array = np.maximum(1, np.round(span_array / step_sessions)).astype(int)
    dt_array = span_array / n_steps_array
    drift_array = (mean_array - 0.5 * var_array) * dt_array
    diffusion_array = np.sqrt(var_array * dt_array)
    with np.errstate(divide="ignore", invalid="ignore"):
        barrier_array = np.where(
            target_array > 0,
            np.log(target_array / close_array[row_array]),
            -np.inf,
        )
    probability_array = np.ones(len(row_array))
    todo_array = np.flatnonzero(barrier_array > 0)
    if todo_array.size == 0:
        return probability_array
    max_steps = int(n_steps_array[todo_array].max())
    shock_cum_array = np.cumsum(
        #: Drawn step by step (rows = steps): the first k steps are the same
        # whatever ``max_steps`` is, so an event does not depend on the others
        np.random.default_rng(DEFAULT_SEED)
        .standard_normal((max_steps, N_SIMULATIONS))
        .T,
        axis=1,
    )
    step_array = np.arange(1, max_steps + 1)
    block = max(1, MC_BLOCK_SIZE // (N_SIMULATIONS * max_steps))
    for start in range(0, todo_array.size, block):
        index_array = todo_array[start : start + block]
        log_path_array = (
            drift_array[index_array, None, None] * step_array
            + diffusion_array[index_array, None, None] * shock_cum_array
        )
        beyond_array = (
            step_array[None, None, :] > n_steps_array[index_array, None, None]
        )
        log_path_array[np.broadcast_to(beyond_array, log_path_array.shape)] = -np.inf
        max_array = log_path_array.max(axis=2)
        probability_array[index_array] = (
            max_array > barrier_array[index_array, None]
        ).mean(axis=1)
    return probability_array


def _count_exit_rows(
    close_array: np.ndarray,
    confirm_array: np.ndarray,
    is_trough_array: np.ndarray,
    pivot_matrix: np.ndarray,
    wave_2_array: np.ndarray,
    wave_4_array: np.ndarray,
    level_2_array: np.ndarray,
    level_4_array: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Row of the exit signal of the count of each wave 2 / wave 4 step.

    From the signal row to the next trough confirmation the count is
    invalidated by a close below its level (``P0`` for wave 2, ``P1`` for
    wave 4). At the next trough the count is checked again: if it goes on
    with the same pivots (a lower wave 2 / wave 4, or the wave 4 of the
    wave 2 count) the exit is the one of the continuation, otherwise the
    count is over (e.g. wave 4 overlapping wave 1, or no valid wave 5) and
    the exit is that confirmation row. -1: no exit up to the end of the
    series. The loop runs backwards over the pivot steps (a few hundred).
    """
    n_rows = len(close_array)
    n_steps = len(confirm_array)
    exit_2_array = np.full(n_steps, -1, dtype=int)
    exit_4_array = np.full(n_steps, -1, dtype=int)
    next_trough = -1
    for step in range(n_steps - 1, -1, -1):
        end = int(confirm_array[next_trough]) if next_trough >= 0 else n_rows
        for is_wave_2, flag_array, level_array, exit_array in (
            (False, wave_4_array, level_4_array, exit_4_array),
            (True, wave_2_array, level_2_array, exit_2_array),
        ):
            if not flag_array[step]:
                continue
            row = int(confirm_array[step])
            below_array = np.flatnonzero(close_array[row + 1 : end] < level_array[step])
            if below_array.size:
                exit_array[step] = row + 1 + int(below_array[0])
            elif next_trough < 0:
                exit_array[step] = -1
            elif (
                is_wave_2
                and wave_2_array[next_trough]
                and np.array_equal(
                    pivot_matrix[next_trough, 3:5], pivot_matrix[step, 3:5]
                )
            ):
                exit_array[step] = exit_2_array[next_trough]
            elif (
                is_wave_2
                and wave_4_array[next_trough]
                and np.array_equal(
                    pivot_matrix[next_trough, 1:4], pivot_matrix[step, 3:6]
                )
            ) or (
                not is_wave_2
                and wave_4_array[next_trough]
                and np.array_equal(
                    pivot_matrix[next_trough, 1:5], pivot_matrix[step, 1:5]
                )
            ):
                exit_array[step] = exit_4_array[next_trough]
            else:
                exit_array[step] = end
        if is_trough_array[step]:
            next_trough = step
    return exit_2_array, exit_4_array


def compute_wave_events(
    prices_df: pd.DataFrame,
    window_peak_through: int,
    horizon_distribution: str = "daily",
) -> pd.DataFrame:
    """Elliott wave signals with their confirmation row (see module doc).

    ``row`` is the session at whose close the signal is known (the trade is
    on the next one), ``extremum_row`` the last pivot of the count,
    ``probability`` the probability of reaching ``target_price`` (buy
    signals only). The exit signal of a buy count ("Stop Wave 2/4") carries
    the ``event_id`` of its buy in ``parent_id`` (-1 otherwise).
    """
    if horizon_distribution not in HORIZON_SESSIONS_DICT:
        raise Exception(" horizon_distribution not valid")
    close_array = prices_df["close"].to_numpy(float)
    n_rows = len(close_array)
    confirm_array, is_peak_array, pivot_matrix = _pivot_snapshots(
        close_array, window_peak_through
    )
    if len(confirm_array) == 0:
        return pd.DataFrame(columns=EVENT_COLUMN_LIST)
    price_matrix = np.where(
        pivot_matrix >= 0, close_array[np.maximum(pivot_matrix, 0)], np.nan
    )
    p0, p1, p2, p3, p4, p5 = price_matrix.T
    is_trough_array = ~is_peak_array
    #: Counts ending at the last pivot (P2 for wave 2, P4 for wave 4, P5
    # for wave 5): price_matrix columns are aligned on the last pivot
    w2_p0, w2_p1, w2_p2 = p3, p4, p5
    w4_p0, w4_p1, w4_p2, w4_p3, w4_p4 = p1, p2, p3, p4, p5
    wave_2_array = is_trough_array & (w2_p0 < w2_p2) & (w2_p2 < w2_p1)
    wave_4_array = (
        is_trough_array
        & (w4_p0 < w4_p2)
        & (w4_p2 < w4_p1)
        & (w4_p3 > w4_p1)
        & (w4_p1 < w4_p4)
        & (w4_p4 < w4_p3)
    )
    len_1, len_3, len_5 = p1 - p0, p3 - p2, p5 - p4
    wave_5_array = (
        is_peak_array
        & (p0 < p2)
        & (p2 < p1)
        & (p3 > p1)
        & (p1 < p4)
        & (p4 < p3)
        & (p5 > p3)
        & ~((len_3 < len_1) & (len_3 < len_5))
    )
    #: Wave 5 = wave 1, capped at wave 3 when wave 3 < wave 1 (wave 3 can
    # not be the shortest)
    w4_len_1, w4_len_3 = w4_p1 - w4_p0, w4_p3 - w4_p2
    target_2_array = w2_p2 + WAVE_3_EXTENSION * (w2_p1 - w2_p0)
    target_4_array = w4_p4 + np.minimum(w4_len_1, w4_len_3)
    exit_2_array, exit_4_array = _count_exit_rows(
        close_array,
        confirm_array,
        is_trough_array,
        pivot_matrix,
        wave_2_array,
        wave_4_array,
        w2_p0,
        w4_p1,
    )
    tradable_array = confirm_array <= n_rows - 2
    last_row_array = pivot_matrix[:, -1]

    part_df_list = []
    for wave, flag_array, target_array, span_array, exit_array in [
        (
            "Wave 2",
            wave_2_array,
            target_2_array,
            pivot_matrix[:, 4] - pivot_matrix[:, 3],
            exit_2_array,
        ),
        (
            "Wave 4",
            wave_4_array,
            target_4_array,
            pivot_matrix[:, 2] - pivot_matrix[:, 1],
            exit_4_array,
        ),
        ("Wave 5", wave_5_array, None, None, None),
    ]:
        index_array = np.flatnonzero(flag_array & tradable_array)
        if index_array.size == 0:
            continue
        part_df = pd.DataFrame(
            {
                "row": confirm_array[index_array],
                "extremum_row": last_row_array[index_array],
                "wave": wave,
                "target_price": np.nan,
                "probability": np.nan,
                "parent_id": -1,
                "exit_row": -1,
            }
        )
        if target_array is not None:
            part_df["target_price"] = target_array[index_array]
            part_df["probability"] = _target_reach_probability(
                close_array,
                confirm_array[index_array],
                target_array[index_array],
                span_array[index_array],
                horizon_distribution,
            )
            part_df["exit_row"] = exit_array[index_array]
        part_df_list.append(part_df)
    if not part_df_list:
        return pd.DataFrame(columns=EVENT_COLUMN_LIST)
    event_df = pd.concat(part_df_list, ignore_index=True)
    event_df["event_id"] = np.arange(len(event_df))
    exit_row_array = event_df["exit_row"].to_numpy(int)
    has_exit_array = (exit_row_array >= 0) & (exit_row_array <= n_rows - 2)
    stop_df = pd.DataFrame(
        {
            "row": exit_row_array[has_exit_array],
            "extremum_row": event_df["extremum_row"].to_numpy(int)[has_exit_array],
            "wave": "Stop " + event_df["wave"].to_numpy(str)[has_exit_array],
            "target_price": np.nan,
            "probability": np.nan,
            "parent_id": event_df["event_id"].to_numpy(int)[has_exit_array],
        }
    )
    stop_df["event_id"] = len(event_df) + np.arange(len(stop_df))
    event_df = pd.concat(
        [event_df.drop(columns=["exit_row"]), stop_df], ignore_index=True
    )
    event_df["signal"] = event_df["wave"].map(lambda x: WAVE_SPEC_DICT[x][0])
    event_df["color"] = event_df["wave"].map(lambda x: WAVE_SPEC_DICT[x][1])
    event_df["date"] = prices_df["date"].to_numpy()[event_df["row"].to_numpy(int)]
    event_df = event_df.astype(
        {"row": int, "extremum_row": int, "event_id": int, "parent_id": int}
    )
    return (
        event_df[EVENT_COLUMN_LIST]
        .sort_values(["row", "event_id"], kind="stable")
        .reset_index(drop=True)
    )


def _active_event_matrix(
    event_df: pd.DataFrame, threshold_array: np.ndarray
) -> np.ndarray:
    """Events kept by each threshold combination, shape (events, combos).

    ``threshold_array`` has one row per combination with the thresholds of
    the wave 2 and wave 4 buys (probability of reaching the target >=
    threshold); the end-of-wave-5 sell is always kept, the exit of a count
    only if its buy is kept.
    """
    wave_array = event_df["wave"].to_numpy()
    probability_array = event_df["probability"].to_numpy(float)[:, None]
    threshold_array = np.atleast_2d(np.asarray(threshold_array, dtype=float))
    active_array = np.zeros((len(event_df), len(threshold_array)), dtype=bool)
    for column, wave in enumerate(["Wave 2", "Wave 4"]):
        active_array |= (wave_array == wave)[:, None] & (
            probability_array >= threshold_array[:, column][None, :]
        )
    active_array |= (wave_array == "Wave 5")[:, None]
    parent_array = event_df["parent_id"].to_numpy(int)
    is_stop_array = parent_array >= 0
    if is_stop_array.any():
        position_array = pd.Index(event_df["event_id"].to_numpy(int)).get_indexer(
            parent_array[is_stop_array]
        )
        active_array[is_stop_array] = active_array[position_array]
    return active_array


def _position_trades(
    event_df: pd.DataFrame, active_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Entry and exit rows (execution session) of one combination.

    Events are walked in row order (the loop runs over the active events,
    not over the prices). On each signal row: a sell (end of wave 5, or the
    exit of the count of the open position) closes the position and blocks
    any buy of that day; otherwise a buy opens the position when flat, or
    makes its count the one of the open position when already long (the
    latest count drives the exit). Exits of other counts are ignored. With
    several buys on the same row the last ``event_id`` wins: wave 4 events
    are numbered after wave 2 ones, so the more advanced count (wave 4)
    drives the exit.
    """
    selected_df = event_df.loc[active_array]
    row_list = selected_df["row"].to_numpy(int).tolist()
    wave_list = selected_df["wave"].tolist()
    id_list = selected_df["event_id"].to_numpy(int).tolist()
    parent_list = selected_df["parent_id"].to_numpy(int).tolist()
    entry_list, exit_list = [], []
    position_id = -1
    i, n_events = 0, len(row_list)
    while i < n_events:
        row = row_list[i]
        is_sell, buy_id = False, -1
        while i < n_events and row_list[i] == row:
            if wave_list[i] == "Wave 5":
                is_sell = True
            elif parent_list[i] >= 0:
                is_sell |= position_id >= 0 and parent_list[i] == position_id
            else:
                buy_id = id_list[i]
            i += 1
        if is_sell:
            if position_id >= 0:
                exit_list.append(row + 1)
                position_id = -1
        elif buy_id >= 0:
            if position_id < 0:
                entry_list.append(row + 1)
            position_id = buy_id
    return np.array(entry_list, dtype=int), np.array(exit_list, dtype=int)


def _performance(
    prices_df: pd.DataFrame,
    event_df: pd.DataFrame,
    active_array: np.ndarray,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> ElliottWavePerformance:
    """Trades of one combination: signal at the close of ``row``, executed
    at the next session (see ``_position_trades``). Returns net of costs."""
    high_array = prices_df["high"].to_numpy(float)
    low_array = prices_df["low"].to_numpy(float)
    entry_array, exit_array = _position_trades(event_df, active_array)
    ret_strategy, _ = strategy_return(
        entry_array, exit_array, high_array, low_array, cost_rate=cost_rate
    )
    trade_list = _trade_list(
        entry_array,
        exit_array,
        prices_df["date"].tolist(),
        high_array,
        low_array,
    )
    _, mean_ret, _, mean_days = _trade_stats(trade_list, cost_rate)
    if trade_list:
        last_trade_date = trade_list[-1][0]
        suggestion = "buy" if trade_list[-1][1] == "buy" else "sell"
    else:
        last_trade_date = None
        suggestion = "no trade"
    return ElliottWavePerformance(
        ret_buy_hold=buy_hold_return(high_array, low_array, cost_rate),
        ret_strategy=ret_strategy,
        trade_list=trade_list,
        mean_days=float(mean_days),
        mean_ret=float(mean_ret),
        last_trade_date=last_trade_date,
        n_trade=len(trade_list) // 2,
        suggestion=suggestion,
    )


def compute_out_of_sample(
    prices_df: pd.DataFrame,
    combination_tuple: tuple[int, float, float, str],
    oos_start_date: date,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> OutOfSamplePerformance | None:
    """One combination from ``oos_start_date``, starting flat (None without
    prices from that date).

    The waves are counted on the whole history, in real time; the signal of
    the last close before the date is executed on the first session.
    """
    prices_df = prices_df.reset_index(drop=True)
    start_date = _as_date(oos_start_date)
    is_oos_array = np.array([_as_date(x) >= start_date for x in prices_df["date"]])
    if not is_oos_array.any():
        return None
    first_row = int(np.argmax(is_oos_array))
    window, threshold_2, threshold_4, horizon = combination_tuple
    event_df = compute_wave_events(prices_df, window, horizon)
    active_array = _active_event_matrix(
        event_df, np.array([threshold_2, threshold_4], dtype=float)
    )[:, 0] & (event_df["row"].to_numpy(int) >= first_row - 1)
    high_array = prices_df["high"].to_numpy(float)
    low_array = prices_df["low"].to_numpy(float)
    entry_array, exit_array = _position_trades(event_df, active_array)
    ret_strategy, _ = strategy_return(
        entry_array, exit_array, high_array, low_array, cost_rate=cost_rate
    )
    return OutOfSamplePerformance(
        start_date=start_date,
        ret_strategy=ret_strategy,
        ret_buy_hold=buy_hold_return(
            high_array[first_row:], low_array[first_row:], cost_rate
        ),
        n_trade=len(exit_array),
    )


class ElliottWavePredictor:
    def __init__(
        self,
        ticker: str,
        prices_df: pd.DataFrame,
        cost_rate: float = TRANSACTION_COST_RATE,
    ):
        """Inizializza il modello con i dati di un'azione."""
        self.cost_rate = cost_rate
        self.ticker = ticker
        self.prices_df = prices_df.reset_index(drop=True)
        self.maxima = []
        self.minima = []
        self.extrema_indexes = []
        self.elliott_waves_df = pd.DataFrame(columns=EVENT_COLUMN_LIST)

    def find_extrema(self, window_peak_through: int | None = 5) -> None:
        """Trova i massimi e minimi locali nei dati."""
        close_array = self.prices_df["close"].to_numpy(float)
        self.maxima = list(
            argrelextrema(close_array, np.greater, order=window_peak_through)[0]
        )
        self.minima = list(
            argrelextrema(close_array, np.less, order=window_peak_through)[0]
        )
        self.extrema_indexes = sorted(self.maxima + self.minima)

    def compute_pl(
        self,
        window_peak_through: int = 10,
        perc_end_of_target_wave_2: float = 0.5,
        perc_end_of_target_wave_4: float = 0.5,
        horizon_distribution: str = "daily",
    ) -> ElliottWavePerformance:
        """Profit/loss of the Elliott waves strategy (see the module doc).

        ``perc_end_of_target_wave_2`` / ``_4``: minimum probability of
        reaching the wave 3 / wave 5 target to buy at the end of wave 2 / 4.
        ``elliott_waves_df`` keeps the signals of this combination.
        """
        self.find_extrema(window_peak_through=window_peak_through)
        event_df = compute_wave_events(
            self.prices_df, window_peak_through, horizon_distribution
        )
        active_array = _active_event_matrix(
            event_df,
            np.array(
                [perc_end_of_target_wave_2, perc_end_of_target_wave_4], dtype=float
            ),
        )[:, 0]
        self.elliott_waves_df = event_df.loc[active_array].reset_index(drop=True)
        return _performance(self.prices_df, event_df, active_array, self.cost_rate)

    def plot_elliott_waves(
        self,
        window_peak_through: int = 5,
        perc_end_of_target_wave_2: float = 0.5,
        perc_end_of_target_wave_4: float = 0.5,
        horizon_distribution: str = "daily",
    ):
        """Crea il grafico con il prezzo dell'azione e i segnali delle onde di Elliott."""
        plt.figure(figsize=(12, 6))
        plt.plot(
            self.prices_df["date"],
            self.prices_df["close"],
            label="Prezzo di chiusura",
            color="blue",
            alpha=0.6,
        )
        self.compute_pl(
            window_peak_through=window_peak_through,
            perc_end_of_target_wave_2=perc_end_of_target_wave_2,
            perc_end_of_target_wave_4=perc_end_of_target_wave_4,
            horizon_distribution=horizon_distribution,
        )
        for date_wave, color in self.elliott_waves_df[["date", "color"]].values:
            plt.axvline(x=date_wave, linestyle="dotted", color=color, alpha=0.7)
        plt.legend()
        plt.title("Analisi Onde di Elliott con Probabilità")
        plt.xlabel("Data")
        plt.ylabel("Prezzo")
        plt.show()

    def update_with_new_price(
        self,
        new_data_df: pd.DataFrame,
        window_peak_through: int = 10,
        perc_end_of_target_wave_2: float = 0.5,
        perc_end_of_target_wave_4: float = 0.5,
        horizon_distribution: str = "daily",
    ) -> ElliottWavePerformance:
        """Aggiunge nuovi prezzi e ricalcola la strategia."""
        self.prices_df = pd.concat(
            [self.prices_df, new_data_df], axis=0, ignore_index=True
        )
        return self.compute_pl(
            window_peak_through=window_peak_through,
            perc_end_of_target_wave_2=perc_end_of_target_wave_2,
            perc_end_of_target_wave_4=perc_end_of_target_wave_4,
            horizon_distribution=horizon_distribution,
        )


def compute_elliott_waves(
    ticker: str,
    prices_df: pd.DataFrame,
    combinations: tuple[int, float, float, str],
    cost_rate: float = TRANSACTION_COST_RATE,
) -> tuple[pd.DataFrame, list[tuple[date, str, float]]]:
    """One combination ``(window, threshold wave 2, threshold wave 4,
    horizon)``: results row and trades."""
    (
        window_peak_through,
        perc_end_of_target_wave_2,
        perc_end_of_target_wave_4,
        horizon_distribution,
    ) = combinations
    ew_obj = ElliottWavePredictor(
        ticker=ticker, prices_df=prices_df, cost_rate=cost_rate
    )
    performance_obj = ew_obj.compute_pl(
        window_peak_through=window_peak_through,
        perc_end_of_target_wave_2=perc_end_of_target_wave_2,
        perc_end_of_target_wave_4=perc_end_of_target_wave_4,
        horizon_distribution=horizon_distribution,
    )
    results_df = pd.DataFrame([_results_row_dict(performance_obj, tuple(combinations))])
    return results_df, performance_obj.trade_list


ELLIOTT_PARAM_GRID_DICT = {
    "window_peak_through": [5, 10, 20, 30, 40],
    "perc_end_of_target_wave_2": [0.0, 0.2, 0.4, 0.6, 0.8],
    "perc_end_of_target_wave_4": [0.0, 0.2, 0.4, 0.6, 0.8],
    "horizon_distribution": ["daily"],
}


def _results_row_dict(
    performance_obj: ElliottWavePerformance,
    combination_tuple: tuple[int, float, float, str],
) -> dict:
    (
        window_peak_through,
        perc_end_of_target_wave_2,
        perc_end_of_target_wave_4,
        horizon_distribution,
    ) = combination_tuple
    return {
        "ret_buy_hold": performance_obj.ret_buy_hold,
        "window_peak_through": window_peak_through,
        "perc_end_of_target_wave_2": perc_end_of_target_wave_2,
        "perc_end_of_target_wave_4": perc_end_of_target_wave_4,
        "ret_strategy": performance_obj.ret_strategy,
        "n_trade": performance_obj.n_trade,
        "mean_ret_ew": performance_obj.mean_ret,
        "mean_days_ew": performance_obj.mean_days,
        "last_trade_date_ew": performance_obj.last_trade_date,
        "suggestion_ew": performance_obj.suggestion,
        "horizon_distribution": horizon_distribution,
    }


def parallel_compute_elliott_waves(
    ticker: str,
    prices_df: pd.DataFrame,
    progress_callback: ProgressCallback | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> pd.DataFrame:
    """Grid search of the Elliott waves parameters.

    Pivots, events and target probabilities (the Monte Carlo part) are
    computed once per (window, horizon); the thresholds only filter those
    events, so every combination costs a numpy trade simulation.
    """
    prices_df = prices_df.reset_index(drop=True)
    window_horizon_list = list(
        itertools.product(
            ELLIOTT_PARAM_GRID_DICT["window_peak_through"],
            ELLIOTT_PARAM_GRID_DICT["horizon_distribution"],
        )
    )
    threshold_array = np.array(
        list(
            itertools.product(
                ELLIOTT_PARAM_GRID_DICT["perc_end_of_target_wave_2"],
                ELLIOTT_PARAM_GRID_DICT["perc_end_of_target_wave_4"],
            )
        ),
        dtype=float,
    )
    update = progress_updater(
        len(window_horizon_list) * len(threshold_array), progress_callback
    )
    row_dict_list = []
    for window, horizon in window_horizon_list:
        event_df = compute_wave_events(prices_df, window, horizon)
        active_array = _active_event_matrix(event_df, threshold_array)
        for column, threshold_tuple in enumerate(threshold_array):
            performance_obj = _performance(
                prices_df, event_df, active_array[:, column], cost_rate
            )
            row_dict_list.append(
                _results_row_dict(
                    performance_obj,
                    (window, *(float(x) for x in threshold_tuple), horizon),
                )
            )
        update(len(threshold_array))
    return pd.DataFrame(row_dict_list)


def wrapper_compute_elliott_waves(
    ticker: str,
    prices_df: pd.DataFrame,
    combinations: tuple[int, float, float, str],
) -> pd.DataFrame:
    results_df, _ = compute_elliott_waves(
        ticker=ticker, prices_df=prices_df, combinations=combinations
    )
    return results_df
