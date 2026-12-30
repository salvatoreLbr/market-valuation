"""Elliott waves strategy (single_name/elliot_waves.py), current model.

Specification: the module docstring of ``elliot_waves.py``. Checks, on
synthetic data only (no network, no DB):
- pivots as known in real time (confirmation row, merge of same-type extrema);
- impulse rules and the events they produce on hand-built zigzags (rows,
  targets, stops and their parents), rule violations producing no event;
- target probabilities against an independent brute-force simulation;
- thresholds, stops active only with their buy, sell priority on the same day,
  trades against a day-by-day loop;
- no look-ahead (truncated series vs full series) on random series;
- grid vs a direct loop, progress callback, BackTesting / schema / CLI;
- edge cases, plus the CLI fixes of rsi_mfi / ret.
"""

import itertools
import time
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import market_valuation
from market_valuation import cli as cli_module
from market_valuation.db import schemas
from market_valuation.db.gateway import Gateway
from market_valuation.montecarlo_engine import DEFAULT_SEED
from market_valuation.single_name import backtesting_strategy as bts
from market_valuation.single_name import elliot_waves as ew

from .conftest import make_prices_df
from .test_cli_and_dependencies import _chart_path_list, _install_fakes

_REPO_DIR = Path(market_valuation.__file__).resolve().parents[2]
WINDOW = 2
#: Cost of each operation agreed for the project (0.1%)
COST = 0.001
STEP_DICT = {"daily": 1, "weekly": 5, "monthly": 21, "yearly": 252}
STRUCT_COLUMN_LIST = ["date", "row", "extremum_row", "wave", "signal", "target_price"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _knot_prices_df(
    knot_list: list[tuple[int, float]], start_index: int = 0
) -> pd.DataFrame:
    """Closes linearly interpolated between (row, close) knots; high/low are
    +-1% of the close."""
    row_array = np.array([row for row, _ in knot_list])
    value_array = np.array([value for _, value in knot_list], dtype=float)
    n = int(row_array[-1]) + 1
    close_array = np.interp(np.arange(n), row_array, value_array)
    return pd.DataFrame(
        {
            "date": [date(2020, 1, 1) + timedelta(days=i) for i in range(n)],
            "open": close_array,
            "high": close_array * 1.01,
            "low": close_array * 0.99,
            "close": close_array,
            "volume": 1000.0,
        },
        index=np.arange(start_index, start_index + n),
    )


#: Impulse P0=100@10, P1=110@20, P2=104@30, P3=125@40, P4=118@50, P5=130@60,
#: then a correction to 115@70 and a rise to 120@80. Waves: 1 = 10, 3 = 21,
#: 5 = 12. With WINDOW=2 the extrema are confirmed 2 rows later.
IMPULSE_KNOT_LIST = [
    (0, 105.0),
    (10, 100.0),
    (20, 110.0),
    (30, 104.0),
    (40, 125.0),
    (50, 118.0),
    (60, 130.0),
    (70, 115.0),
    (80, 120.0),
]


def _impulse_knots(**override_dict) -> list[tuple[int, float]]:
    """IMPULSE_KNOT_LIST with some knot values replaced, by row: r30=99."""
    value_dict = dict(IMPULSE_KNOT_LIST)
    for key, value in override_dict.items():
        value_dict[int(key[1:])] = value
    return sorted(value_dict.items())


def _events(prices_df, window=WINDOW, horizon="daily") -> pd.DataFrame:
    return ew.compute_wave_events(prices_df, window, horizon)


def _event_tuple_list(event_df: pd.DataFrame) -> list[tuple]:
    return [
        (int(row), int(ext), wave)
        for row, ext, wave in event_df[["row", "extremum_row", "wave"]].itertuples(
            index=False
        )
    ]


def _strict_extrema(close_array: np.ndarray, window: int) -> list[tuple[int, bool]]:
    """Loop reference of the extrema: strictly above (below) every neighbour
    within ``window`` on both sides, full window only (rows < window and
    rows > n - 1 - window are ignored)."""
    n = len(close_array)
    extremum_list = []
    for m in range(window, n - window):
        neighbour_list = [
            close_array[j] for j in range(m - window, m + window + 1) if j != m
        ]
        if all(close_array[m] > v for v in neighbour_list):
            extremum_list.append((m, True))
        elif all(close_array[m] < v for v in neighbour_list):
            extremum_list.append((m, False))
    return extremum_list


def _reference_snapshots(close_array, window) -> list[tuple[int, bool, list[int]]]:
    """Loop reference of the real-time pivots: (confirm row, is_peak, pivots)."""
    pivot_list: list[int] = []
    last_is_peak = None
    snapshot_list = []
    for m, is_peak in _strict_extrema(close_array, window):
        if pivot_list and is_peak == last_is_peak:
            better = (
                close_array[m] > close_array[pivot_list[-1]]
                if is_peak
                else close_array[m] < close_array[pivot_list[-1]]
            )
            if not better:
                continue
            pivot_list[-1] = m
        else:
            pivot_list.append(m)
            last_is_peak = is_peak
        snapshot_list.append((m + window, is_peak, list(pivot_list)))
    return snapshot_list


def _is_wave_2(price_list: list[float]) -> bool:
    if len(price_list) < 3:
        return False
    p0, p1, p2 = price_list[-3:]
    return p0 < p2 < p1


def _is_wave_4(price_list: list[float]) -> bool:
    if len(price_list) < 5:
        return False
    p0, p1, p2, p3, p4 = price_list[-5:]
    return p0 < p2 < p1 and p3 > p1 and p1 < p4 < p3


def _is_wave_5(price_list: list[float]) -> bool:
    if len(price_list) < 6:
        return False
    p0, p1, p2, p3, p4, p5 = price_list[-6:]
    len_1, len_3, len_5 = p1 - p0, p3 - p2, p5 - p4
    return (
        p0 < p2 < p1
        and p3 > p1
        and p1 < p4 < p3
        and p5 > p3
        and not (len_3 < len_1 and len_3 < len_5)
    )


def _reference_exit(close_array, snapshot_list, step: int, kind: int) -> int | None:
    """Exit row of the count of a wave ``kind`` (2 or 4) buy at ``step``
    (recursive, forward), None if the count is still alive at the end."""
    n = len(close_array)
    confirm, _, pivot_list = snapshot_list[step]
    price_list = [close_array[r] for r in pivot_list]
    level = price_list[-3] if kind == 2 else price_list[-4]
    next_step = next(
        (j for j in range(step + 1, len(snapshot_list)) if not snapshot_list[j][1]),
        None,
    )
    end = snapshot_list[next_step][0] if next_step is not None else n
    for j in range(confirm + 1, end):
        if close_array[j] < level:
            return j
    if next_step is None:
        return None
    next_pivot_list = snapshot_list[next_step][2]
    next_price_list = [close_array[r] for r in next_pivot_list]
    if (
        kind == 2
        and _is_wave_2(next_price_list)
        and next_pivot_list[-3:-1] == pivot_list[-3:-1]
    ):
        return _reference_exit(close_array, snapshot_list, next_step, 2)
    if (
        kind == 2
        and _is_wave_4(next_price_list)
        and next_pivot_list[-5:-2] == pivot_list[-3:]
    ):
        return _reference_exit(close_array, snapshot_list, next_step, 4)
    if (
        kind == 4
        and _is_wave_4(next_price_list)
        and next_pivot_list[-5:-1] == pivot_list[-5:-1]
    ):
        return _reference_exit(close_array, snapshot_list, next_step, 4)
    return end


def _reference_events(close_array, window) -> list[dict]:
    """Loop reference of the events (no probabilities): one dict per event,
    stops carry the (row, wave) of their buy in ``parent``."""
    n = len(close_array)
    snapshot_list = _reference_snapshots(close_array, window)
    event_list = []
    for step, (confirm, is_peak, pivot_list) in enumerate(snapshot_list):
        if confirm > n - 2:
            continue
        price_list = [close_array[r] for r in pivot_list]
        candidate_list = []
        if not is_peak and _is_wave_2(price_list):
            p0, p1, p2 = price_list[-3:]
            candidate_list.append(("Wave 2", p2 + 1.618 * (p1 - p0), 2))
        if not is_peak and _is_wave_4(price_list):
            p0, p1, p2, p3, p4 = price_list[-5:]
            candidate_list.append(("Wave 4", p4 + min(p1 - p0, p3 - p2), 4))
        if is_peak and _is_wave_5(price_list):
            candidate_list.append(("Wave 5", np.nan, None))
        for wave, target, kind in candidate_list:
            event_list.append(
                {
                    "row": confirm,
                    "extremum_row": pivot_list[-1],
                    "wave": wave,
                    "target_price": target,
                    "parent": None,
                }
            )
            if kind is None:
                continue
            exit_row = _reference_exit(close_array, snapshot_list, step, kind)
            if exit_row is not None and exit_row <= n - 2:
                event_list.append(
                    {
                        "row": exit_row,
                        "extremum_row": pivot_list[-1],
                        "wave": "Stop " + wave,
                        "target_price": np.nan,
                        "parent": (confirm, wave),
                    }
                )
    return event_list


def _canonical_events(event_df: pd.DataFrame) -> list[tuple]:
    """Events without ids: stops refer to their buy by (row, wave)."""
    id_dict = {
        int(event_id): (int(row), wave)
        for event_id, row, wave in event_df[["event_id", "row", "wave"]].itertuples(
            index=False
        )
    }
    out_list = []
    for row, ext, wave, target, parent_id in event_df[
        ["row", "extremum_row", "wave", "target_price", "parent_id"]
    ].itertuples(index=False):
        out_list.append(
            (
                int(row),
                int(ext),
                wave,
                None if pd.isna(target) else round(float(target), 9),
                None if parent_id < 0 else id_dict[int(parent_id)],
            )
        )
    return sorted(out_list, key=repr)


def _canonical_reference(event_list: list[dict]) -> list[tuple]:
    return sorted(
        [
            (
                e["row"],
                e["extremum_row"],
                e["wave"],
                None
                if pd.isna(e["target_price"])
                else round(float(e["target_price"]), 9),
                e["parent"],
            )
            for e in event_list
        ],
        key=repr,
    )


def _reference_probability(
    close_array: np.ndarray,
    row: int,
    target: float,
    span: int,
    horizon: str,
    shock_array: np.ndarray,
) -> float:
    """Brute force of the documented GBM, path by path and step by step in
    price space, on the given standard normal shocks (paths x steps)."""
    if target <= 0 or target <= close_array[row]:
        return 1.0
    ret_list = [close_array[i + 1] / close_array[i] - 1 for i in range(row)]
    mu = float(np.mean(ret_list))
    sigma = float(np.std(ret_list, ddof=1)) if len(ret_list) > 1 else 0.0
    span = max(span, 1)
    n_steps = max(1, round(span / STEP_DICT[horizon]))
    dt = span / n_steps
    hit = 0
    for path in range(shock_array.shape[0]):
        price = close_array[row]
        for step in range(n_steps):
            price *= np.exp(
                (mu - 0.5 * sigma**2) * dt
                + sigma * np.sqrt(dt) * shock_array[path, step]
            )
            if price > target:
                hit += 1
                break
    return hit / shock_array.shape[0]


def _seeded_shocks(n_steps: int) -> np.ndarray:
    """Shocks of the documented seed, drawn step by step (paths x steps)."""
    return (
        np.random.default_rng(DEFAULT_SEED)
        .standard_normal((n_steps, ew.N_SIMULATIONS))
        .T
    )


def _reference_position_trades(event_df, active_array) -> list[tuple[str, int]]:
    """Day-by-day loop of the position rules: (op, execution row)."""
    by_row_dict: dict[int, list] = {}
    for row, wave, event_id, parent_id, active in zip(
        event_df["row"].astype(int),
        event_df["wave"],
        event_df["event_id"].astype(int),
        event_df["parent_id"].astype(int),
        active_array,
        strict=True,
    ):
        if active:
            by_row_dict.setdefault(row, []).append((event_id, wave, parent_id))
    trade_list, position_id = [], None
    for row in sorted(by_row_dict):
        item_list = sorted(by_row_dict[row])
        is_sell = any(wave == "Wave 5" for _, wave, _ in item_list) or any(
            parent_id >= 0 and parent_id == position_id for _, _, parent_id in item_list
        )
        buy_id_list = [
            event_id
            for event_id, wave, parent_id in item_list
            if wave in ("Wave 2", "Wave 4")
        ]
        if is_sell:
            if position_id is not None:
                trade_list.append(("sell", row + 1))
                position_id = None
        elif buy_id_list:
            if position_id is None:
                trade_list.append(("buy", row + 1))
            position_id = buy_id_list[-1]
    return trade_list


def _brute_force_performance(prices_df, event_df, active_array):
    """Return of the reference trades: buy at the high, sell at the low,
    open position at the last low."""
    high_array = prices_df["high"].to_numpy(float)
    low_array = prices_df["low"].to_numpy(float)
    trade_list = _reference_position_trades(event_df, active_array)
    growth, entry = 1.0, None
    for op, t in trade_list:
        if op == "buy":
            entry = t
        else:
            growth *= low_array[t] * (1 - COST) / (high_array[entry] * (1 + COST))
            entry = None
    if entry is not None:
        growth *= low_array[-1] / (high_array[entry] * (1 + COST))
    return growth - 1, trade_list


def _event_df(row_list: list[tuple]) -> pd.DataFrame:
    """Synthetic event frame: (row, wave, probability, event_id, parent_id),
    sorted like compute_wave_events (row, event_id)."""
    event_df = pd.DataFrame(
        row_list, columns=["row", "wave", "probability", "event_id", "parent_id"]
    )
    event_df["signal"] = event_df["wave"].map(lambda w: ew.WAVE_SPEC_DICT[w][0])
    return event_df.sort_values(["row", "event_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Pivots
# --------------------------------------------------------------------------
def test_impulse_pivot_snapshots():
    close_array = _knot_prices_df(IMPULSE_KNOT_LIST)["close"].to_numpy()
    confirm_array, is_peak_array, pivot_matrix = ew._pivot_snapshots(close_array, 2)
    assert confirm_array.tolist() == [12, 22, 32, 42, 52, 62, 72]
    assert is_peak_array.tolist() == [False, True, False, True, False, True, False]
    assert pivot_matrix.tolist() == [
        [-1, -1, -1, -1, -1, 10],
        [-1, -1, -1, -1, 10, 20],
        [-1, -1, -1, 10, 20, 30],
        [-1, -1, 10, 20, 30, 40],
        [-1, 10, 20, 30, 40, 50],
        [10, 20, 30, 40, 50, 60],
        [20, 30, 40, 50, 60, 70],
    ]


def test_unconfirmed_extremum_is_ignored():
    """The trough at 70 needs the close of row 72: absent on 72 rows."""
    close_array = _knot_prices_df(IMPULSE_KNOT_LIST)["close"].to_numpy()
    confirm_array, _, _ = ew._pivot_snapshots(close_array[:72], 2)
    assert confirm_array.tolist() == [12, 22, 32, 42, 52, 62]
    confirm_array, _, _ = ew._pivot_snapshots(close_array[:73], 2)
    assert confirm_array.tolist()[-1] == 72


@pytest.mark.parametrize(
    ("second_value", "expected_confirm_list", "expected_last_list"),
    [
        #: higher second peak: replaces the first, at its own confirmation
        (115.0, [12, 22, 34, 46], [10, 20, 32, 44]),
        #: lower second peak: ignored, no snapshot at 34
        (109.0, [12, 22, 46], [10, 20, 44]),
    ],
)
def test_consecutive_peaks_merge(
    second_value, expected_confirm_list, expected_last_list
):
    """Peak 110@20, plateau 107 on rows 24..28 (no strict trough), second
    peak @32, then trough 95@44 and a rise to 100@52."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (24, 107.0),
        (28, 107.0),
        (32, second_value),
        (44, 95.0),
        (52, 100.0),
    ]
    close_array = _knot_prices_df(knot_list)["close"].to_numpy()
    confirm_array, is_peak_array, pivot_matrix = ew._pivot_snapshots(close_array, 2)
    assert confirm_array.tolist() == expected_confirm_list
    assert pivot_matrix[:, -1].tolist() == expected_last_list
    #: alternation kept: trough, peak, (peak replaced), trough
    pivot_list = [r for r in pivot_matrix[-1].tolist() if r >= 0]
    assert len(pivot_list) == 3
    assert is_peak_array[-1] == np.False_
    if second_value > 110:
        assert pivot_matrix[2].tolist() == [-1, -1, -1, -1, 10, 32]
        assert is_peak_array[2]


def test_consecutive_troughs_merge():
    """Trough 100@10, plateau 103 on rows 14..18, lower trough 98@22 replaces
    it; a higher one would be ignored."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (14, 103.0),
        (18, 103.0),
        (22, 98.0),
        (32, 110.0),
        (40, 105.0),
    ]
    close_array = _knot_prices_df(knot_list)["close"].to_numpy()
    confirm_array, is_peak_array, pivot_matrix = ew._pivot_snapshots(close_array, 2)
    assert confirm_array.tolist() == [12, 24, 34]
    assert pivot_matrix[1].tolist() == [-1, -1, -1, -1, -1, 22]
    assert pivot_matrix[2].tolist() == [-1, -1, -1, -1, 22, 32]
    assert is_peak_array.tolist() == [False, False, True]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("window", [2, 3, 5, 10])
def test_pivot_snapshots_match_reference(seed, window):
    close_array = make_prices_df(600, seed=seed)["close"].to_numpy()
    confirm_array, is_peak_array, pivot_matrix = ew._pivot_snapshots(
        close_array, window
    )
    reference_list = _reference_snapshots(close_array, window)
    assert confirm_array.tolist() == [c for c, _, _ in reference_list]
    assert is_peak_array.tolist() == [p for _, p, _ in reference_list]
    for row_list, (_, _, pivot_list) in zip(
        pivot_matrix.tolist(), reference_list, strict=True
    ):
        tail_list = pivot_list[-ew.N_PIVOTS :]
        assert row_list == [-1] * (ew.N_PIVOTS - len(tail_list)) + tail_list
    #: alternation of the pivots
    last_pivot_list = reference_list[-1][2]
    peak_flag_list = [close_array[r] for r in last_pivot_list]
    assert len(peak_flag_list) == len(last_pivot_list)


# --------------------------------------------------------------------------
# Events on hand-built zigzags
# --------------------------------------------------------------------------
def _stop_parent_list(event_df: pd.DataFrame) -> list[tuple[int, int, str]]:
    """(stop row, parent buy row, parent wave) of every exit event."""
    buy_dict = {
        int(event_id): (int(row), wave)
        for event_id, row, wave in event_df[["event_id", "row", "wave"]].itertuples(
            index=False
        )
    }
    stop_df = event_df[event_df["parent_id"] >= 0]
    return sorted(
        (int(row), *buy_dict[int(parent_id)])
        for row, parent_id in stop_df[["row", "parent_id"]].itertuples(index=False)
    )


def _trade_rows(prices_df, perf_obj) -> list[tuple[int, str]]:
    date_list = prices_df["date"].tolist()
    return [(date_list.index(d), op) for d, op, _ in perf_obj.trade_list]


def _pl_all(prices_df, window=WINDOW):
    return ew.ElliottWavePredictor("T", prices_df).compute_pl(window, 0.0, 0.0, "daily")


def test_extremum_with_partial_left_window_is_ignored():
    """argrelextrema finds the trough at row 1 (clipped window): ignored."""
    knot_list = [(0, 101.0), (1, 100.0), (10, 110.0), (20, 105.0), (30, 112.0)]
    close_array = _knot_prices_df(knot_list)["close"].to_numpy()
    assert 1 in ew.find_extrema_indexes(close_array, 2).tolist()
    confirm_array, is_peak_array, pivot_matrix = ew._pivot_snapshots(close_array, 2)
    assert confirm_array.tolist() == [12, 22]
    assert is_peak_array.tolist() == [True, False]
    assert pivot_matrix[-1].tolist() == [-1, -1, -1, -1, 10, 20]


def test_impulse_events():
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    event_df = _events(prices_df)
    assert list(event_df.columns) == ew.EVENT_COLUMN_LIST
    #: wave 2 of the count 10-20-30, wave 2 of 30-40-50 and wave 4 of
    #: 10..50 (both at 52), wave 5 of 10..60. The trough at 70 (confirmed at
    #: 72) ends every count: 115 < 118 (no wave 2 of 50-60-70), 115 < 125
    #: (no wave 4 of 30..70); the wave 2 count of 10-20-30 went on as the
    #: wave 4 of 10..50, so its exit is that of the wave 4.
    assert _event_tuple_list(event_df) == [
        (32, 30, "Wave 2"),
        (52, 50, "Wave 2"),
        (52, 50, "Wave 4"),
        (62, 60, "Wave 5"),
        (72, 30, "Stop Wave 2"),
        (72, 50, "Stop Wave 2"),
        (72, 50, "Stop Wave 4"),
    ]
    target_list = event_df["target_price"].tolist()
    assert target_list[0] == pytest.approx(104 + 1.618 * 10)
    assert target_list[1] == pytest.approx(118 + 1.618 * 21)
    #: wave 5 = min(W1 = 10, W3 = 21)
    assert target_list[2] == pytest.approx(118 + 10)
    assert all(np.isnan(target_list[3:]))
    assert event_df["signal"].tolist() == ["buy"] * 3 + ["sell"] * 4
    assert event_df["color"].tolist() == [
        "black",
        "black",
        "orange",
        "red",
        "grey",
        "grey",
        "grey",
    ]
    assert event_df["date"].tolist() == [
        prices_df["date"].iloc[r] for r in (32, 52, 52, 62, 72, 72, 72)
    ]
    assert event_df["event_id"].is_unique
    assert event_df["parent_id"].iloc[:4].eq(-1).all()
    assert event_df["parent_id"].iloc[4:].tolist() == (
        event_df["event_id"].iloc[:3].tolist()
    )
    prob_array = event_df["probability"].to_numpy()
    assert np.all((prob_array[:3] >= 0) & (prob_array[:3] <= 1))
    assert np.isnan(prob_array[3:]).all()


def test_impulse_trades_all_buys():
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    perf_obj = _pl_all(prices_df)
    high_array, low_array = prices_df["high"].to_numpy(), prices_df["low"].to_numpy()
    date_list = prices_df["date"].tolist()
    #: buy at the high of 33, the buys of 52 only change the count of the
    #: position, sell at the low of 63 (end of wave 5); the exits at 72 find
    #: no position
    assert perf_obj.trade_list == [
        (date_list[33], "buy", high_array[33]),
        (date_list[63], "sell", low_array[63]),
    ]
    assert perf_obj.ret_strategy == pytest.approx(
        low_array[63] * 0.999 / (high_array[33] * 1.001) - 1
    )
    assert perf_obj.n_trade == 1
    assert perf_obj.suggestion == "sell"
    assert perf_obj.mean_days == 30.0
    assert perf_obj.ret_buy_hold == pytest.approx(
        low_array[-1] / (high_array[0] * 1.001) - 1
    )


RULE_CASE_LIST = [
    #: wave 2 below the start of wave 1 (P2 = 99 < P0 = 100)
    (
        {"r30": 99.0},
        [(32, 30, "Wave 2"), (52, 50, "Wave 4"), (62, 60, "Wave 5")],
        [(52, 50, "Wave 2")],
    ),
    #: wave 2 equal to P0 (rule is strict)
    (
        {"r30": 100.0},
        [(32, 30, "Wave 2"), (52, 50, "Wave 4"), (62, 60, "Wave 5")],
        [],
    ),
    #: wave 3 not beyond wave 1 (P3 = 109 < P1 = 110)
    (
        {"r40": 109.0, "r50": 105.0, "r60": 112.0},
        [(52, 50, "Wave 4"), (62, 60, "Wave 5")],
        [(32, 30, "Wave 2")],
    ),
    #: wave 4 overlapping wave 1 (P4 = 108 < P1 = 110)
    (
        {"r50": 108.0},
        [(52, 50, "Wave 4"), (62, 60, "Wave 5")],
        [(32, 30, "Wave 2"), (52, 50, "Wave 2")],
    ),
    #: wave 4 at P1 (strict rule)
    ({"r50": 110.0}, [(52, 50, "Wave 4"), (62, 60, "Wave 5")], []),
    #: wave 5 not beyond wave 3 (P5 = 124 < P3 = 125)
    ({"r60": 124.0}, [(62, 60, "Wave 5")], [(52, 50, "Wave 4")]),
    #: wave 5 equal to P3 (strict rule)
    ({"r60": 125.0}, [(62, 60, "Wave 5")], [(52, 50, "Wave 4")]),
    #: wave 3 the shortest: W1 = 10, W3 = 112 - 104 = 8, W5 = 125 - 111 = 14
    (
        {"r40": 112.0, "r50": 111.0, "r60": 125.0, "r70": 105.0},
        [(62, 60, "Wave 5")],
        [(52, 50, "Wave 4")],
    ),
]


@pytest.mark.parametrize(
    ("override_dict", "absent_list", "present_list"), RULE_CASE_LIST
)
def test_rule_violations_produce_no_event(override_dict, absent_list, present_list):
    event_tuple_list = _event_tuple_list(
        _events(_knot_prices_df(_impulse_knots(**override_dict)))
    )
    for event_tuple in absent_list:
        assert event_tuple not in event_tuple_list, event_tuple_list
    for event_tuple in present_list:
        assert event_tuple in event_tuple_list, event_tuple_list


def test_wave_3_shorter_than_wave_1():
    """W1 = 10, W3 = 9 (113 - 104): the wave 5 target is capped at W3
    (111 + 9); W5 = 3 (114 - 111) < W3 so wave 3 is not the shortest."""
    event_df = _events(
        _knot_prices_df(_impulse_knots(r40=113.0, r50=111.0, r60=114.0, r70=105.0))
    )
    assert (62, 60, "Wave 5") in _event_tuple_list(event_df)
    wave_4_series = event_df[event_df["wave"] == "Wave 4"].iloc[0]
    assert wave_4_series["row"] == 52
    assert wave_4_series["target_price"] == pytest.approx(111 + 9)


def test_stop_wave_2_close_below_p0():
    """Buy at the end of wave 2 (signal 32), then the close falls below
    P0 = 100 before the next trough (95@44, confirmed at 46)."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (30, 104.0),
        (34, 108.0),
        (44, 95.0),
        (60, 102.0),
    ]
    prices_df = _knot_prices_df(knot_list)
    close_array = prices_df["close"].to_numpy()
    expected_stop = int(
        np.flatnonzero((np.arange(len(close_array)) > 32) & (close_array < 100))[0]
    )
    assert 34 < expected_stop < 46
    event_df = _events(prices_df)
    assert _event_tuple_list(event_df) == [
        (32, 30, "Wave 2"),
        (expected_stop, 30, "Stop Wave 2"),
    ]
    buy_series, stop_series = event_df.iloc[0], event_df.iloc[1]
    assert stop_series["parent_id"] == buy_series["event_id"]
    assert stop_series["signal"] == "sell"
    assert stop_series["color"] == "grey"
    assert np.isnan(stop_series["target_price"])
    assert np.isnan(stop_series["probability"])
    assert _trade_rows(prices_df, _pl_all(prices_df)) == [
        (33, "buy"),
        (expected_stop + 1, "sell"),
    ]


def test_count_over_at_overlapping_trough():
    """Wave 2 of 10-20-30 (P0 = 100). The next trough 106@50 (confirmed at
    52) is above P0 but overlaps wave 1 (106 < P1 = 110): no wave 4, the
    count is over at 52. 106@50 starts the wave 2 of 30-40-50 (P0 = 104),
    which ends at the first close < 104 (before the trough 90@70)."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (30, 104.0),
        (40, 115.0),
        (50, 106.0),
        (54, 109.0),
        (70, 90.0),
        (80, 95.0),
    ]
    prices_df = _knot_prices_df(knot_list)
    close_array = prices_df["close"].to_numpy()
    row_array = np.arange(len(close_array))
    expected_stop = int(np.flatnonzero((row_array > 52) & (close_array < 104))[0])
    assert expected_stop < 72
    event_df = _events(prices_df)
    assert _event_tuple_list(event_df) == [
        (32, 30, "Wave 2"),
        (52, 50, "Wave 2"),
        (52, 30, "Stop Wave 2"),
        (expected_stop, 50, "Stop Wave 2"),
    ]
    assert _stop_parent_list(event_df) == [
        (52, 32, "Wave 2"),
        (expected_stop, 52, "Wave 2"),
    ]
    #: no close below P0 = 100 before 52
    assert (close_array[33:52] >= 100).all()
    #: the exit of the position (count of 32) is at 52: the buy of the same
    #: day is blocked, the exit of the other count is ignored
    assert _trade_rows(prices_df, _pl_all(prices_df)) == [(33, "buy"), (53, "sell")]


def test_stop_wave_4_close_below_p1():
    """Wave 4 buy at 52 (P1 = 110); after a peak 122@55 (not beyond P3) the
    price falls to 105@65 (trough confirmed at 67). The wave 4 count (and the
    wave 2 count of 10-20-30, continued by it) ends at the first close < 110;
    the wave 2 of 30-40-50 (P0 = 104) ends at 67: the trough 105 is no lower
    wave 2 / wave 4 of its count."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (30, 104.0),
        (40, 125.0),
        (50, 118.0),
        (55, 122.0),
        (65, 105.0),
        (75, 112.0),
    ]
    prices_df = _knot_prices_df(knot_list)
    close_array = prices_df["close"].to_numpy()
    row_array = np.arange(len(close_array))
    expected_stop = int(np.flatnonzero((row_array > 52) & (close_array < 110))[0])
    assert expected_stop == 63
    event_df = _events(prices_df)
    assert _stop_parent_list(event_df) == [
        (63, 32, "Wave 2"),
        (63, 52, "Wave 4"),
        (67, 52, "Wave 2"),
    ]
    assert _trade_rows(prices_df, _pl_all(prices_df)) == [(33, "buy"), (64, "sell")]


def test_wave_2_continued_by_lower_wave_2():
    """Trough 106@30 (wave 2, signal 32), plateau 108 (no peak), lower
    trough 103@42 (still above P0 = 100): the same count with a lower wave 2
    (signal 44). The trough 105@65 overlaps wave 1: both buys end at 67,
    where the wave 2 of 42-55-65 starts (blocked by the exit)."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (30, 106.0),
        (34, 108.0),
        (38, 108.0),
        (42, 103.0),
        (55, 115.0),
        (65, 105.0),
        (75, 108.0),
    ]
    prices_df = _knot_prices_df(knot_list)
    event_df = _events(prices_df)
    assert _event_tuple_list(event_df) == [
        (32, 30, "Wave 2"),
        (44, 42, "Wave 2"),
        (67, 65, "Wave 2"),
        (67, 30, "Stop Wave 2"),
        (67, 42, "Stop Wave 2"),
    ]
    assert _stop_parent_list(event_df) == [(67, 32, "Wave 2"), (67, 44, "Wave 2")]
    assert _trade_rows(prices_df, _pl_all(prices_df)) == [(33, "buy"), (68, "sell")]


def test_wave_4_continued_by_lower_wave_4():
    """Impulse with a lower wave 4: 118@50, plateau 121, 114@62 (still above
    P1 = 110), wave 5 to 135@72 (signal 74), then 120@82 (signal 84): the
    trough 120 overlaps the new wave 1 (P1 = 125) so every count ends at 84,
    where the wave 2 of 62-72-82 is bought."""
    knot_list = [
        (0, 105.0),
        (10, 100.0),
        (20, 110.0),
        (30, 104.0),
        (40, 125.0),
        (50, 118.0),
        (54, 121.0),
        (58, 121.0),
        (62, 114.0),
        (72, 135.0),
        (82, 120.0),
        (90, 125.0),
    ]
    prices_df = _knot_prices_df(knot_list)
    event_df = _events(prices_df)
    buy_list = [e for e in _event_tuple_list(event_df) if not e[2].startswith("Stop")]
    assert buy_list == [
        (32, 30, "Wave 2"),
        (52, 50, "Wave 2"),
        (52, 50, "Wave 4"),
        (64, 62, "Wave 2"),
        (64, 62, "Wave 4"),
        (74, 72, "Wave 5"),
        (84, 82, "Wave 2"),
    ]
    wave_4_df = event_df[event_df["wave"] == "Wave 4"]
    assert wave_4_df["target_price"].tolist() == pytest.approx([118 + 10, 114 + 10])
    assert _stop_parent_list(event_df) == [
        (84, 32, "Wave 2"),
        (84, 52, "Wave 2"),
        (84, 52, "Wave 4"),
        (84, 64, "Wave 2"),
        (84, 64, "Wave 4"),
    ]
    #: sold at the end of wave 5; at 84 flat: the exits are not sell days,
    #: the new wave 2 is bought and still open
    perf_obj = _pl_all(prices_df)
    assert _trade_rows(prices_df, perf_obj) == [
        (33, "buy"),
        (75, "sell"),
        (85, "buy"),
    ]
    assert perf_obj.suggestion == "buy"


def test_count_alive_at_the_end_has_no_exit():
    """Wave 2 bought at 32 with no later trough and no close below P0."""
    knot_list = [(0, 105.0), (10, 100.0), (20, 110.0), (30, 104.0), (50, 120.0)]
    prices_df = _knot_prices_df(knot_list)
    event_df = _events(prices_df)
    assert _event_tuple_list(event_df) == [(32, 30, "Wave 2")]
    perf_obj = _pl_all(prices_df)
    assert _trade_rows(prices_df, perf_obj) == [(33, "buy")]
    assert perf_obj.ret_strategy == pytest.approx(
        prices_df["low"].iloc[-1] / (prices_df["high"].iloc[33] * 1.001) - 1
    )


def test_exit_on_last_row_is_dropped():
    """Exit of the impulse counts at 72: needs row 73 to be executed."""
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    assert _stop_parent_list(_events(prices_df.iloc[:73])) == []
    assert len(_stop_parent_list(_events(prices_df.iloc[:74]))) == 3


@pytest.mark.parametrize("seed", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("window", [2, 3, 5, 10])
def test_random_events_match_reference(seed, window):
    prices_df = make_prices_df(700, seed=seed)
    close_array = prices_df["close"].to_numpy()
    event_df = _events(prices_df, window)
    assert _canonical_events(event_df) == _canonical_reference(
        _reference_events(close_array, window)
    )
    assert event_df["event_id"].is_unique
    assert event_df["row"].is_monotonic_increasing
    assert (event_df["row"] <= len(prices_df) - 2).all()
    #: at most one exit per buy, after the buy
    stop_df = event_df[event_df["parent_id"] >= 0]
    assert stop_df["parent_id"].is_unique
    row_by_id_series = event_df.set_index("event_id")["row"]
    assert (
        stop_df["row"].to_numpy() > row_by_id_series[stop_df["parent_id"]].to_numpy()
    ).all()


def test_signal_on_last_row_is_dropped():
    """Wave 5 confirmed at 62: needs row 63 to be executed."""
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    assert (62, 60, "Wave 5") not in _event_tuple_list(_events(prices_df.iloc[:63]))
    assert (62, 60, "Wave 5") in _event_tuple_list(_events(prices_df.iloc[:64]))


# --------------------------------------------------------------------------
# Probabilities
# --------------------------------------------------------------------------
@pytest.mark.parametrize("horizon", ["daily", "weekly", "monthly", "yearly"])
def test_impulse_probabilities_match_brute_force(horizon):
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    close_array = prices_df["close"].to_numpy()
    event_df = _events(prices_df, horizon=horizon)
    #: every buy has a wave 1 of 10 sessions: same number of steps
    max_steps = max(1, round(10 / STEP_DICT[horizon]))
    shock_array = _seeded_shocks(max_steps)
    for _, event_series in event_df[event_df["signal"] == "buy"].iterrows():
        expected = _reference_probability(
            close_array,
            int(event_series["row"]),
            float(event_series["target_price"]),
            10,
            horizon,
            shock_array,
        )
        assert event_series["probability"] == pytest.approx(expected, abs=1e-12), (
            event_series["wave"],
            event_series["row"],
        )


@pytest.mark.parametrize("horizon", ["daily", "weekly", "monthly", "yearly"])
@pytest.mark.parametrize(
    ("row", "target_factor", "span"),
    [(150, 1.03, 20), (300, 1.10, 45), (420, 1.01, 3), (250, 1.2, 1), (99, 1.05, 0)],
)
def test_single_event_probability_brute_force(horizon, row, target_factor, span):
    close_array = make_prices_df(500, seed=9)["close"].to_numpy()
    target = close_array[row] * target_factor
    probability = ew._target_reach_probability(
        close_array, np.array([row]), np.array([target]), np.array([span]), horizon
    )[0]
    n_steps = max(1, round(max(span, 1) / STEP_DICT[horizon]))
    expected = _reference_probability(
        close_array, row, target, span, horizon, _seeded_shocks(n_steps)
    )
    assert probability == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("row", "target_factor", "span", "horizon"),
    [(150, 1.03, 20, "daily"), (300, 1.10, 45, "weekly"), (420, 1.02, 30, "monthly")],
)
def test_probability_vs_independent_simulation(row, target_factor, span, horizon):
    """Independent seed and many paths: the 1000-path estimate is within
    sampling error of the model value."""
    close_array = make_prices_df(500, seed=9)["close"].to_numpy()
    target = close_array[row] * target_factor
    probability = ew._target_reach_probability(
        close_array, np.array([row]), np.array([target]), np.array([span]), horizon
    )[0]
    ret_array = close_array[1 : row + 1] / close_array[:row] - 1
    mu, sigma = ret_array.mean(), ret_array.std(ddof=1)
    n_steps = max(1, round(span / STEP_DICT[horizon]))
    dt = span / n_steps
    shock_array = np.random.default_rng(12345).standard_normal((200_000, n_steps))
    log_path_array = np.cumsum(
        (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shock_array, axis=1
    )
    expected = float(
        (close_array[row] * np.exp(log_path_array.max(axis=1)) > target).mean()
    )
    tolerance = 4 * np.sqrt(max(expected * (1 - expected), 1e-4) / 1000) + 0.005
    assert abs(probability - expected) <= tolerance, (probability, expected)


def test_probability_increases_with_span_and_decreases_with_target():
    close_array = make_prices_df(500, seed=9)["close"].to_numpy()
    row = 300
    span_prob_array = ew._target_reach_probability(
        close_array,
        np.array([row] * 3),
        np.array([close_array[row] * 1.05] * 3),
        np.array([5, 20, 80]),
        "daily",
    )
    assert np.all(np.diff(span_prob_array) >= 0)
    target_prob_array = ew._target_reach_probability(
        close_array,
        np.array([row] * 3),
        close_array[row] * np.array([1.01, 1.05, 1.2]),
        np.array([30] * 3),
        "daily",
    )
    assert np.all(np.diff(target_prob_array) <= 0)


def test_target_already_reached_or_non_positive():
    close_array = make_prices_df(300, seed=1)["close"].to_numpy()
    probability_array = ew._target_reach_probability(
        close_array,
        np.array([100, 100, 100, 100]),
        np.array([close_array[100], close_array[100] * 0.9, 0.0, -5.0]),
        np.array([10, 10, 10, 10]),
        "daily",
    )
    assert probability_array.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_zero_volatility_probability():
    """Constant returns of 1%: sigma 0, deterministic path S0*exp(0.01*k)."""
    close_array = 100 * 1.01 ** np.arange(200)
    row, span = 100, 10
    reachable = close_array[row] * np.exp(0.01 * span) * 0.999
    unreachable = close_array[row] * np.exp(0.01 * span) * 1.001
    probability_array = ew._target_reach_probability(
        close_array,
        np.array([row, row]),
        np.array([reachable, unreachable]),
        np.array([span, span]),
        "daily",
    )
    assert probability_array.tolist() == [1.0, 0.0]


def test_probability_uses_returns_up_to_row_only():
    """Changing the closes after the row does not change the probability."""
    close_array = make_prices_df(500, seed=9)["close"].to_numpy()
    other_array = close_array.copy()
    other_array[301:] *= 3
    args_tuple = (np.array([300]), np.array([close_array[300] * 1.05]), np.array([30]))
    assert (
        ew._target_reach_probability(close_array, *args_tuple, "daily")[0]
        == ew._target_reach_probability(other_array, *args_tuple, "daily")[0]
    )


def test_probability_of_an_event_does_not_depend_on_other_events():
    """The probability of an event is a property of that event (prices up to
    its row, target, span): adding an event with a longer span to the same
    call does not change it (shocks drawn step by step)."""
    close_array = make_prices_df(500, seed=9)["close"].to_numpy()
    alone = ew._target_reach_probability(
        close_array,
        np.array([300]),
        np.array([close_array[300] * 1.05]),
        np.array([20]),
        "daily",
    )[0]
    together = ew._target_reach_probability(
        close_array,
        np.array([300, 400]),
        np.array([close_array[300] * 1.05, close_array[400] * 1.05]),
        np.array([20, 60]),
        "daily",
    )[0]
    assert alone == together


@pytest.mark.parametrize("horizon", ["hourly", "", "Daily"])
def test_unknown_horizon_raises(horizon):
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    with pytest.raises(Exception, match="horizon_distribution not valid"):
        ew.compute_wave_events(prices_df, 2, horizon)
    with pytest.raises(Exception, match="horizon_distribution not valid"):
        ew._target_reach_probability(
            prices_df["close"].to_numpy(),
            np.array([30]),
            np.array([200.0]),
            np.array([10]),
            horizon,
        )
    #: also without any extremum
    with pytest.raises(Exception, match="horizon_distribution not valid"):
        ew.compute_wave_events(make_prices_df(10).assign(close=1.0), 2, horizon)


# --------------------------------------------------------------------------
# Thresholds, active events, trades
# --------------------------------------------------------------------------
def test_active_event_matrix():
    event_df = _event_df(
        [
            (10, "Wave 2", 0.5, 0, -1),
            (20, "Wave 4", 0.3, 1, -1),
            (30, "Wave 5", np.nan, 2, -1),
            (25, "Stop Wave 4", np.nan, 3, 1),
            (15, "Stop Wave 2", np.nan, 4, 0),
        ]
    )
    threshold_array = np.array(
        [[0.0, 0.0], [0.5, 0.3], [0.51, 0.3], [0.5, 0.31], [1.0, 1.0]]
    )
    active_array = ew._active_event_matrix(event_df, threshold_array)
    assert active_array.shape == (5, 5)
    #: _event_df sorts by row: wave 2, its stop, wave 4, its stop, wave 5
    assert event_df["row"].tolist() == [10, 15, 20, 25, 30]
    assert active_array.tolist() == [
        [True, True, False, True, False],
        [True, True, False, True, False],
        [True, True, True, False, False],
        [True, True, True, False, False],
        [True, True, True, True, True],
    ]
    #: a single combination as a 1-D array
    assert ew._active_event_matrix(event_df, np.array([0.51, 0.31]))[:, 0].tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]


def test_active_event_matrix_empty():
    active_array = ew._active_event_matrix(
        pd.DataFrame(columns=ew.EVENT_COLUMN_LIST), np.array([[0.2, 0.2], [0.4, 0.4]])
    )
    assert active_array.shape == (0, 2)


def _prices_for_rows(n: int) -> pd.DataFrame:
    close_array = 100 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "date": [date(2021, 1, 1) + timedelta(days=i) for i in range(n)],
            "high": close_array + 0.5,
            "low": close_array - 0.5,
            "close": close_array,
        }
    )


def _rows(perf_obj) -> list[tuple[int, str]]:
    """(execution row, op) for _prices_for_rows (row = day - 1)."""
    return [(d.day - 1, op) for d, op, _ in perf_obj.trade_list]


def _run(row_list: list[tuple], n: int = 20, active_list: list | None = None):
    event_df = _event_df(row_list)
    active_array = (
        np.ones(len(event_df), dtype=bool)
        if active_list is None
        else np.array(active_list, dtype=bool)
    )
    perf_obj = ew._performance(_prices_for_rows(n), event_df, active_array)
    assert [(op, t) for t, op in _rows(perf_obj)] == _reference_position_trades(
        event_df, active_array
    )
    return perf_obj


def test_wave_5_sell_wins_on_same_day_when_long():
    """Long from 3 (signal 2); buy and end of wave 5 both at 5: sell on 6."""
    perf_obj = _run(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (5, "Wave 4", 0.9, 1, -1),
            (5, "Wave 5", np.nan, 2, -1),
        ],
        n=12,
    )
    assert _rows(perf_obj) == [(3, "buy"), (6, "sell")]
    assert perf_obj.ret_strategy == pytest.approx(
        (106 - 0.5) * 0.999 / ((103 + 0.5) * 1.001) - 1
    )


def test_wave_5_blocks_buy_when_flat():
    perf_obj = _run([(4, "Wave 2", 0.9, 0, -1), (4, "Wave 5", np.nan, 1, -1)], n=12)
    assert perf_obj.trade_list == []
    assert perf_obj.suggestion == "no trade"


def test_exit_of_position_blocks_buy_of_same_day():
    perf_obj = _run(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (6, "Wave 2", 0.9, 1, -1),
            (6, "Stop Wave 2", np.nan, 2, 0),
            (9, "Wave 4", 0.9, 3, -1),
        ]
    )
    assert _rows(perf_obj) == [(3, "buy"), (7, "sell"), (10, "buy")]


def test_exit_blocks_buy_and_exit_of_unheld_count_is_ignored():
    """The exit of the held count blocks the buy of the same row; the exit
    of a count that never drove the position is ignored."""
    perf_obj = _run(
        [
            (4, "Wave 2", 0.9, 0, -1),
            (4, "Stop Wave 4", np.nan, 2, 1),
            (1, "Wave 4", 0.9, 1, -1),
            (8, "Stop Wave 2", np.nan, 3, 0),
        ],
        active_list=None,
    )
    #: the wave 4 buy at 1 opens, its exit at 4 closes and blocks the
    #: wave 2 buy of that day; the exit of the never-held wave 2 is ignored
    assert _rows(perf_obj) == [(2, "buy"), (5, "sell")]
    perf_obj = _run(
        [
            (4, "Wave 2", 0.9, 0, -1),
            (4, "Stop Wave 4", np.nan, 2, 1),
            (1, "Wave 4", 0.9, 1, -1),
            (8, "Stop Wave 2", np.nan, 3, 0),
        ],
        #: wave 4 filtered (and so its exit): wave 2 bought at 4, exit at 8
        #: (rows sorted: W4@1, W2@4, Stop W4@4, Stop W2@8)
        active_list=[False, True, False, True],
    )
    assert _rows(perf_obj) == [(5, "buy"), (9, "sell")]


def test_exit_of_unheld_count_does_not_block_buy_when_long():
    """Long on the wave 2 count (signal 2): on row 5 the exit of a count
    never held and a new buy: not a sell day, the new buy drives the
    position, whose exit (8) sells."""
    perf_obj = _run(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (3, "Wave 2", 0.9, 1, -1),
            (5, "Wave 4", 0.9, 2, -1),
            (5, "Stop Wave 2", np.nan, 3, 1),
            (6, "Stop Wave 2", np.nan, 4, 0),
            (8, "Stop Wave 4", np.nan, 5, 2),
        ],
        active_list=[True, False, True, True, True, True],
    )
    assert _rows(perf_obj) == [(3, "buy"), (9, "sell")]


def test_latest_buy_drives_the_exit():
    """Long from the wave 2 buy (signal 2); the wave 4 buy at 4 becomes the
    count of the position: the exit of the wave 2 count (6) is ignored, the
    exit of the wave 4 count (8) sells."""
    perf_obj = _run(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (4, "Wave 4", 0.9, 1, -1),
            (6, "Stop Wave 2", np.nan, 2, 0),
            (8, "Stop Wave 4", np.nan, 3, 1),
        ]
    )
    assert _rows(perf_obj) == [(3, "buy"), (9, "sell")]
    #: with the wave 4 buy filtered the wave 2 exit sells at 7
    event_df = _event_df(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (4, "Wave 4", 0.1, 1, -1),
            (6, "Stop Wave 2", np.nan, 2, 0),
            (8, "Stop Wave 4", np.nan, 3, 1),
        ]
    )
    active_array = ew._active_event_matrix(event_df, np.array([0.5, 0.5]))[:, 0]
    assert active_array.tolist() == [True, False, True, False]
    assert _rows(ew._performance(_prices_for_rows(20), event_df, active_array)) == [
        (3, "buy"),
        (7, "sell"),
    ]


def test_two_buys_same_row_position_follows_the_last_event_id():
    """Wave 2 and wave 4 buys on the same row: the position follows the one
    with the higher event_id (the wave 4, as compute_wave_events numbers the
    wave 2 events first)."""
    perf_obj = _run(
        [
            (2, "Wave 2", 0.9, 0, -1),
            (2, "Wave 4", 0.9, 1, -1),
            (5, "Stop Wave 2", np.nan, 2, 0),
            (8, "Stop Wave 4", np.nan, 3, 1),
        ]
    )
    assert _rows(perf_obj) == [(3, "buy"), (9, "sell")]


def test_stop_inactive_when_parent_filtered():
    """The stop of a filtered wave 2 buy does not close the position opened
    by the wave 4 buy."""
    prices_df = _prices_for_rows(20)
    event_df = _event_df(
        [
            (2, "Wave 4", 0.9, 0, -1),
            (4, "Wave 2", 0.1, 1, -1),
            (6, "Stop Wave 2", np.nan, 2, 1),
            (10, "Wave 5", np.nan, 3, -1),
        ]
    )
    active_array = ew._active_event_matrix(event_df, np.array([0.5, 0.5]))[:, 0]
    assert active_array.tolist() == [True, False, False, True]
    perf_obj = ew._performance(prices_df, event_df, active_array)
    assert _rows(perf_obj) == [(3, "buy"), (11, "sell")]
    #: with the wave 2 buy active it becomes the count of the position and
    #: its stop sells at 7
    active_array = ew._active_event_matrix(event_df, np.array([0.0, 0.5]))[:, 0]
    perf_obj = ew._performance(prices_df, event_df, active_array)
    assert _rows(perf_obj) == [(3, "buy"), (7, "sell")]


def test_threshold_filters_buys():
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    event_df = _events(prices_df)
    prob_array = event_df["probability"].to_numpy()
    above = float(np.nanmax(prob_array[:3])) + 1e-9
    perf_obj = ew.ElliottWavePredictor("T", prices_df).compute_pl(
        2, above, above, "daily"
    )
    assert perf_obj.trade_list == []
    assert perf_obj.suggestion == "no trade"
    predictor_obj = ew.ElliottWavePredictor("T", prices_df)
    predictor_obj.compute_pl(2, above, 0.0, "daily")
    #: elliott_waves_df keeps only the active events: wave 4, wave 5 and the
    #: exit of the wave 4 count
    assert predictor_obj.elliott_waves_df["wave"].tolist() == [
        "Wave 4",
        "Wave 5",
        "Stop Wave 4",
    ]


@pytest.mark.parametrize("seed", [1, 2, 3, 6])
@pytest.mark.parametrize("window", [3, 5])
def test_performance_vs_brute_force(seed, window):
    prices_df = make_prices_df(900, seed=seed)
    event_df = ew.compute_wave_events(prices_df, window, "daily")
    threshold_array = np.array(
        list(itertools.product([0.0, 0.2, 0.6], [0.0, 0.4, 0.8]))
    )
    active_matrix = ew._active_event_matrix(event_df, threshold_array)
    date_list = prices_df["date"].tolist()
    n_trade_total = 0
    for column in range(len(threshold_array)):
        perf_obj = ew._performance(prices_df, event_df, active_matrix[:, column])
        ret, ref_trade_list = _brute_force_performance(
            prices_df, event_df, active_matrix[:, column]
        )
        assert perf_obj.ret_strategy == pytest.approx(ret, rel=1e-12, abs=1e-12)
        assert [(op, date_list.index(d)) for d, op, _ in perf_obj.trade_list] == (
            ref_trade_list
        )
        assert perf_obj.n_trade == len(ref_trade_list) // 2
        n_trade_total += perf_obj.n_trade
    assert n_trade_total > 0


# --------------------------------------------------------------------------
# No look-ahead
# --------------------------------------------------------------------------
def _known_by(event_df: pd.DataFrame, cut: int) -> pd.DataFrame:
    return event_df[event_df["row"] <= cut - 1].reset_index(drop=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("window", [3, 5, 10])
@pytest.mark.parametrize("horizon", ["daily", "weekly"])
def test_event_structure_has_no_look_ahead(seed, window, horizon):
    """Rows, waves, targets, stops and parents of the events known at the
    close of ``cut`` do not change when later prices are added."""
    prices_df = make_prices_df(700, seed=seed)
    full_df = ew.compute_wave_events(prices_df, window, horizon)
    assert len(full_df) > 0
    for cut in range(40, 699, 23):
        trunc_df = ew.compute_wave_events(prices_df.iloc[: cut + 1], window, horizon)
        assert _canonical_events(_known_by(trunc_df, cut)) == _canonical_events(
            _known_by(full_df, cut)
        ), f"cut={cut}"
        pd.testing.assert_frame_equal(
            _known_by(trunc_df, cut)[STRUCT_COLUMN_LIST],
            _known_by(full_df, cut)[STRUCT_COLUMN_LIST],
            check_dtype=False,
            obj=f"events cut={cut}",
        )


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("window", [3, 5, 10])
def test_event_probability_has_no_look_ahead(seed, window):
    """The probability known at the close of ``cut`` must not change when
    later prices are added."""
    prices_df = make_prices_df(700, seed=seed)
    full_df = ew.compute_wave_events(prices_df, window, "daily")
    mismatch_list = []
    for cut in range(40, 699, 23):
        trunc_df = ew.compute_wave_events(prices_df.iloc[: cut + 1], window, "daily")
        left_array = _known_by(trunc_df, cut)["probability"].to_numpy(float)
        right_array = _known_by(full_df, cut)["probability"].to_numpy(float)
        if not np.array_equal(left_array, right_array, equal_nan=True):
            mismatch_list.append(
                (cut, float(np.nanmax(np.abs(left_array - right_array))))
            )
    assert mismatch_list == []


def _trades_until(trade_list: list, cut_date) -> list:
    return [trade for trade in trade_list if trade[0] <= cut_date]


@pytest.mark.parametrize("seed", [1, 4, 7])
@pytest.mark.parametrize(
    "combination_tuple",
    [(3, 0.0, 0.0, "daily"), (5, 0.0, 0.0, "daily"), (10, 0.0, 0.0, "weekly")],
)
def test_trades_have_no_look_ahead_without_thresholds(seed, combination_tuple):
    prices_df = make_prices_df(700, seed=seed)
    _, full_trade_list = ew.compute_elliott_waves("T", prices_df, combination_tuple)
    for cut in range(60, 699, 13):
        _, trunc_trade_list = ew.compute_elliott_waves(
            "T", prices_df.iloc[: cut + 1], combination_tuple
        )
        cut_date = prices_df["date"].iloc[cut]
        assert _trades_until(trunc_trade_list, cut_date) == _trades_until(
            full_trade_list, cut_date
        ), f"cut={cut}"


@pytest.mark.parametrize("seed", [1, 4, 7])
@pytest.mark.parametrize(
    "combination_tuple",
    [(3, 0.2, 0.4, "daily"), (5, 0.4, 0.2, "daily"), (10, 0.6, 0.6, "monthly")],
)
def test_trades_have_no_look_ahead_with_thresholds(seed, combination_tuple):
    prices_df = make_prices_df(700, seed=seed)
    _, full_trade_list = ew.compute_elliott_waves("T", prices_df, combination_tuple)
    mismatch_list = []
    for cut in range(60, 699, 13):
        _, trunc_trade_list = ew.compute_elliott_waves(
            "T", prices_df.iloc[: cut + 1], combination_tuple
        )
        cut_date = prices_df["date"].iloc[cut]
        if _trades_until(trunc_trade_list, cut_date) != _trades_until(
            full_trade_list, cut_date
        ):
            mismatch_list.append(cut)
    assert mismatch_list == []


# --------------------------------------------------------------------------
# Grid, compute_elliott_waves, BackTesting, schema
# --------------------------------------------------------------------------
def test_grid_definition():
    grid_dict = ew.ELLIOTT_PARAM_GRID_DICT
    assert list(grid_dict) == [
        "window_peak_through",
        "perc_end_of_target_wave_2",
        "perc_end_of_target_wave_4",
        "horizon_distribution",
    ]
    assert grid_dict["window_peak_through"] == [5, 10, 20, 30, 40]
    assert grid_dict["perc_end_of_target_wave_2"] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert grid_dict["perc_end_of_target_wave_4"] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert grid_dict["horizon_distribution"] == ["daily"]


def test_grid_equals_direct_loop():
    prices_df = make_prices_df(500, seed=2)
    callback_obj = mock.Mock()
    grid_df = ew.parallel_compute_elliott_waves(
        "T", prices_df, progress_callback=callback_obj
    )
    assert len(grid_df) == 125
    expected_df = pd.concat(
        [
            ew.compute_elliott_waves("T", prices_df, combination_tuple)[0]
            for combination_tuple in itertools.product(
                *ew.ELLIOTT_PARAM_GRID_DICT.values()
            )
        ],
        ignore_index=True,
    )
    assert list(grid_df.columns) == list(expected_df.columns)
    pd.testing.assert_frame_equal(grid_df, expected_df, check_exact=True)
    assert "perc_end_of_target_wave_3" not in grid_df.columns
    assert "perc_end_of_target_wave_5" not in grid_df.columns
    fraction_list = [call_obj.args[0] for call_obj in callback_obj.call_args_list]
    assert fraction_list[-1] == 1.0
    assert fraction_list == sorted(fraction_list)
    assert (grid_df["n_trade"] > 0).any()


def test_grid_non_zero_index():
    prices_df = make_prices_df(400, seed=5)
    shifted_df = prices_df.set_axis(np.arange(1000, 1400))
    pd.testing.assert_frame_equal(
        ew.parallel_compute_elliott_waves("T", shifted_df),
        ew.parallel_compute_elliott_waves("T", prices_df),
    )


def test_compute_elliott_waves_matches_compute_pl():
    prices_df = make_prices_df(600, seed=4)
    combination_tuple = (10, 0.2, 0.4, "daily")
    result_df, trade_list = ew.compute_elliott_waves("T", prices_df, combination_tuple)
    perf_obj = ew.ElliottWavePredictor("T", prices_df).compute_pl(*combination_tuple)
    assert trade_list == perf_obj.trade_list
    assert result_df["ret_strategy"].iloc[0] == perf_obj.ret_strategy
    assert result_df["n_trade"].iloc[0] == perf_obj.n_trade
    assert result_df["perc_end_of_target_wave_2"].iloc[0] == 0.2
    assert result_df["perc_end_of_target_wave_4"].iloc[0] == 0.4


@pytest.mark.parametrize(
    "combination_list", [[10, 0.5, 0.5, 0.5, 0.5, "daily"], [10, 0.5, "daily"]]
)
def test_compute_elliott_waves_rejects_old_combinations(combination_list):
    with pytest.raises(ValueError):
        ew.compute_elliott_waves("T", make_prices_df(200), combination_list)


def test_grid_does_not_use_multiprocessing():
    assert not hasattr(ew, "multiprocessing")


def test_grid_performance_6000_rows(capsys):
    prices_df = make_prices_df(6000, seed=3)
    t0 = time.perf_counter()
    grid_df = ew.parallel_compute_elliott_waves("T", prices_df)
    elapsed = time.perf_counter() - t0
    assert len(grid_df) == 125
    with capsys.disabled():
        print(f"\n[perf] Elliott grid on 6000 rows: {elapsed:.2f}s")
    assert elapsed < 30


class _FakeCompany:
    ticker = "TEST"

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        return pd.DataFrame({"symbol": ["TEST"], "shortname": ["Test Co"]})


def test_backtesting_elliott_saves_best_combination(no_network):
    prices_df = make_prices_df(500, seed=2)
    gateway_obj = mock.create_autospec(Gateway, instance=True)
    backtesting_obj = bts.BackTesting(
        company=_FakeCompany(), data_gateway=gateway_obj, prices_df=prices_df
    )
    strategy_dict = backtesting_obj.backtesting_elliott_waves_strategy()
    gateway_obj.save_strategy_elliott_waves.assert_called_once()
    assert strategy_dict["percEndOfTargetWave3"] is None
    assert strategy_dict["percEndOfTargetWave5"] is None
    schemas.StocksSimulationElliottWavesCreate(**strategy_dict)
    #: chosen on the first 70% only; the saved return is on the whole history
    grid_df = ew.parallel_compute_elliott_waves("T", prices_df.iloc[:350])
    best_df = grid_df.loc[
        (grid_df["window_peak_through"] == strategy_dict["window_peak_through"])
        & (
            grid_df["perc_end_of_target_wave_2"]
            == strategy_dict["percEndOfTargetWave2"]
        )
        & (
            grid_df["perc_end_of_target_wave_4"]
            == strategy_dict["percEndOfTargetWave4"]
        )
    ]
    assert best_df["ret_strategy"].iloc[0] == grid_df["ret_strategy"].max()
    assert strategy_dict["oosStartDate"] == prices_df["date"].iloc[350]
    combination_list = [
        strategy_dict["window_peak_through"],
        strategy_dict["percEndOfTargetWave2"],
        strategy_dict["percEndOfTargetWave4"],
        strategy_dict["horizonDistribution"],
    ]
    result_df, trade_list = ew.compute_elliott_waves("T", prices_df, combination_list)
    assert strategy_dict["maxStrategyRetEW"] == result_df["ret_strategy"].iloc[0]
    record_dict_list = gateway_obj.save_trades_list.call_args.args[0]
    assert [
        (r["tradeDate"], r["trade"], r["tradePrice"]) for r in record_dict_list
    ] == (trade_list)
    assert {r["indicator"] for r in record_dict_list} <= {"EW"}


def _ew_record_dict(**override_dict) -> dict:
    record_dict = {
        "userId": 1,
        "ticker": "T",
        "shortName": "T Co",
        "analysisDate": "2026-12-01T00:00:00",
        "firstDatePrice": date(2020, 1, 1),
        "firstPrice": 1.0,
        "lastDatePrice": date(2026, 1, 1),
        "lastPrice": 2.0,
        "interval": "1d",
        "period": "max",
        "nDays": 10,
        "retBuyHold": 1.0,
        "window_peak_through": 5,
        "percEndOfTargetWave2": 0.2,
        "percEndOfTargetWave4": 0.4,
        "horizonDistribution": "daily",
        "maxStrategyRetEW": 0.1,
        "suggestionEW": "buy",
        "lastDateTradeEW": None,
        "nTradeEW": 0,
        "meanRetEW": 0.0,
        "meanDaysEW": 0.0,
    }
    record_dict.update(override_dict)
    return record_dict


def test_schema_wave_3_and_5_optional():
    obj = schemas.StocksSimulationElliottWavesCreate(**_ew_record_dict())
    assert obj.percEndOfTargetWave3 is None and obj.percEndOfTargetWave5 is None
    obj = schemas.StocksSimulationElliottWavesCreate(
        **_ew_record_dict(percEndOfTargetWave3=None, percEndOfTargetWave5=None)
    )
    assert obj.percEndOfTargetWave3 is None
    #: old rows with values still read
    obj = schemas.StocksSimulationElliottWaves(
        id=1, **_ew_record_dict(percEndOfTargetWave3=0.4, percEndOfTargetWave5=0.3)
    )
    assert obj.percEndOfTargetWave5 == 0.3
    obj = schemas.StocksSimulationElliottWaves(id=2, **_ew_record_dict())
    assert obj.percEndOfTargetWave3 is None


@pytest.mark.parametrize("field", ["percEndOfTargetWave2", "percEndOfTargetWave4"])
def test_schema_wave_2_and_4_required(field):
    record_dict = _ew_record_dict()
    del record_dict[field]
    with pytest.raises(ValueError):
        schemas.StocksSimulationElliottWavesCreate(**record_dict)


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------
def test_empty_prices_df():
    prices_df = make_prices_df(10).iloc[:0]
    event_df = ew.compute_wave_events(prices_df, 5, "daily")
    assert event_df.empty and list(event_df.columns) == ew.EVENT_COLUMN_LIST
    perf_obj = ew.ElliottWavePredictor("T", prices_df).compute_pl(5, 0.0, 0.0, "daily")
    assert perf_obj.n_trade == 0
    assert perf_obj.suggestion == "no trade"
    assert np.isnan(perf_obj.ret_buy_hold)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_very_short_series(n):
    perf_obj = ew.ElliottWavePredictor("T", make_prices_df(n)).compute_pl(
        5, 0.0, 0.0, "daily"
    )
    assert perf_obj.n_trade == 0 and perf_obj.trade_list == []


def test_fewer_extrema_than_a_count():
    """Trough, peak, trough not making a wave 2 (lower low): no event."""
    knot_list = [(0, 105.0), (10, 100.0), (20, 110.0), (30, 95.0), (40, 99.0)]
    prices_df = _knot_prices_df(knot_list)
    assert len(ew._pivot_snapshots(prices_df["close"].to_numpy(), 2)[0]) == 3
    assert _events(prices_df).empty
    #: only two pivots
    assert _events(
        _knot_prices_df([(0, 105.0), (10, 100.0), (20, 110.0), (30, 108.0)])
    ).empty


def test_monotone_and_flat_prices():
    for close_array in (np.linspace(10, 20, 300), np.full(300, 50.0)):
        prices_df = make_prices_df(300).assign(
            close=close_array, high=close_array, low=close_array
        )
        assert _events(prices_df, 5).empty
        perf_obj = ew.ElliottWavePredictor("T", prices_df).compute_pl(5, 0.0, 0.0)
        assert perf_obj.n_trade == 0 and perf_obj.suggestion == "no trade"


def test_non_zero_based_index():
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST, start_index=500)
    zero_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    pd.testing.assert_frame_equal(_events(prices_df), _events(zero_df))
    perf_obj = ew.ElliottWavePredictor("T", prices_df).compute_pl(2, 0.0, 0.0)
    assert perf_obj == ew.ElliottWavePredictor("T", zero_df).compute_pl(2, 0.0, 0.0)
    _, trade_list = ew.compute_elliott_waves("T", prices_df, (2, 0.0, 0.0, "daily"))
    assert trade_list == perf_obj.trade_list


def test_update_with_new_price_recomputes():
    prices_df = _knot_prices_df(IMPULSE_KNOT_LIST)
    predictor_obj = ew.ElliottWavePredictor("T", prices_df.iloc[:60])
    assert predictor_obj.compute_pl(2, 0.0, 0.0).suggestion == "buy"
    perf_obj = predictor_obj.update_with_new_price(
        prices_df.iloc[60:],
        window_peak_through=2,
        perc_end_of_target_wave_2=0.0,
        perc_end_of_target_wave_4=0.0,
    )
    assert perf_obj.suggestion == "sell"
    assert len(predictor_obj.prices_df) == len(prices_df)


def test_plot_elliott_waves_runs(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    predictor_obj = ew.ElliottWavePredictor("T", _knot_prices_df(IMPULSE_KNOT_LIST))
    predictor_obj.plot_elliott_waves(2, 0.0, 0.0, "daily")
    #: 3 buys, wave 5 and the 3 exits at 72
    assert len(predictor_obj.elliott_waves_df) == 7
    plt.close("all")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
@pytest.fixture
def runner_obj() -> CliRunner:
    return CliRunner()


def _spy_compute(monkeypatch) -> list:
    call_list = []
    real_compute = cli_module.compute_elliott_waves

    def _spy(**kwargs):
        call_list.append(list(kwargs["combinations"]))
        return real_compute(**kwargs)

    monkeypatch.setattr(cli_module, "compute_elliott_waves", _spy)
    return call_list


def test_cli_elliott_waves_positional_args(
    runner_obj, monkeypatch, tmp_path, no_network
):
    monkeypatch.chdir(tmp_path)
    call_dict = _install_fakes(monkeypatch, make_prices_df(500, seed=3))
    call_list = _spy_compute(monkeypatch)
    result_obj = runner_obj.invoke(
        cli_module.company,
        ["elliott_waves", "--horizon-distr", "weekly", "TEST", "10", "0.3", "0.2"],
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert call_list == [[10, 0.3, 0.2, "weekly"]]
    assert call_dict["args_tuple"] == ("TEST", "max", "1d")
    output = result_obj.output
    for line in [
        "#- window_peak_through: 10",
        "#- perc_end_of_target_wave_2: 0.3",
        "#- perc_end_of_target_wave_4: 0.2",
        "#- horizon_distr: weekly",
    ]:
        assert line in output
    assert "wave_3" not in output and "wave_5" not in output
    _, trade_list = ew.compute_elliott_waves(
        "TEST", make_prices_df(500, seed=3), [10, 0.3, 0.2, "weekly"]
    )
    assert f"#- n_trades: {len(trade_list) // 2}" in output
    assert len(_chart_path_list(tmp_path)) == 1


def test_cli_elliott_waves_defaults(runner_obj, monkeypatch, tmp_path, no_network):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, make_prices_df(300, seed=1))
    call_list = _spy_compute(monkeypatch)
    result_obj = runner_obj.invoke(cli_module.company, ["elliott_waves", "TEST"])
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert call_list == [[5, 0.5, 0.5, "daily"]]


def test_cli_elliott_waves_rejects_old_six_arguments(runner_obj, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log_dict = _install_fakes(monkeypatch, make_prices_df(300))
    result_obj = runner_obj.invoke(
        cli_module.company, ["elliott_waves", "TEST", "10", "0.9", "0.4", "0.8", "0.3"]
    )
    assert result_obj.exit_code == 2, result_obj.output
    assert log_dict["n_calls"] == 0
    result_obj = runner_obj.invoke(
        cli_module.company, ["elliott_waves", "--horizon-distr", "hourly", "TEST"]
    )
    assert result_obj.exit_code == 2


# --------------------------------------------------------------------------
# CLI fixes (rsi_mfi on a short series, ret options) and market page
# --------------------------------------------------------------------------
def test_cli_rsi_mfi_indicator_never_available(runner_obj, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, make_prices_df(n=10, seed=1))
    result_obj = runner_obj.invoke(
        cli_module.company, ["rsi_mfi", "TEST", "14", "30", "70"]
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert result_obj.exception is None
    assert "Not enough prices" in result_obj.output
    assert "### Results for" not in result_obj.output
    assert _chart_path_list(tmp_path) == []


@pytest.mark.parametrize(
    "option_list",
    [
        [],
        ["--buy-frequency", "SETTIMANALE"],
        ["--sell-frequency", "SETTIMANALE"],
    ],
)
def test_cli_ret_requires_frequencies(runner_obj, monkeypatch, tmp_path, option_list):
    monkeypatch.chdir(tmp_path)
    log_dict = _install_fakes(monkeypatch, make_prices_df(300))
    result_obj = runner_obj.invoke(
        cli_module.company, ["ret", *option_list, "TEST", "1", "1"]
    )
    assert result_obj.exit_code == 2, result_obj.output
    assert "Missing option" in result_obj.output
    assert _chart_path_list(tmp_path) == []
    assert log_dict["n_calls"] == 0


def test_cli_ret_with_frequencies_runs(runner_obj, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, make_prices_df(300))
    result_obj = runner_obj.invoke(
        cli_module.company,
        [
            "ret",
            "--buy-frequency",
            "MENSILE",
            "--sell-frequency",
            "SETTIMANALE",
            "--",
            "TEST",
            "-1",
            "1",
        ],
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert len(_chart_path_list(tmp_path)) == 1


def test_market_page_uses_style_map():
    source = (_REPO_DIR / "src/market_valuation/pages/2_market.py").read_text()
    assert ".applymap" not in source
    assert ".style.map(" in source
