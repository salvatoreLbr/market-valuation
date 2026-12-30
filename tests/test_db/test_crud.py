"""CRUD helpers (``db/crud.py``) on an in-memory SQLite engine."""

import inspect
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from market_valuation.db import crud, models, schemas
from market_valuation.db.crud import (
    create_record,
    create_table,
    delete_record,
    get_latest,
    get_table,
)

INJECTION_VALUE_LIST = [
    "x' or 1==1 or '",
    "x' OR '1'='1",
    '\'; DROP TABLE "Watchlist"; --',
    "__import__('os').system('echo pwned')",
    "==999",
]


def _column_name_list(model) -> list:
    return [column_obj.name for column_obj in model.__table__.columns]


@pytest.fixture
def watchlist_session_obj(db_session_obj):
    info_list = [
        {"userId": 999, "ticker": "boh", "shortName": "ecclà"},
        {"userId": 123, "ticker": "boh", "shortName": "ecclà"},
        {"userId": 123, "ticker": "AAPL", "shortName": None},
    ]
    assert create_table(db_session_obj, models.Watchlist, info_list) == (True, "ok")
    return db_session_obj


#########################
#### create_table #######
#########################
def test_create_table_and_filter(watchlist_session_obj):
    all_df = get_table(watchlist_session_obj, models.Watchlist)
    assert all_df.shape[0] == 3
    filtered_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"userId": 999}
    )
    assert filtered_df.shape[0] == 1
    assert filtered_df.iloc[0]["ticker"] == "boh"


def test_create_table_empty_list(db_session_obj):
    assert create_table(db_session_obj, models.Watchlist, []) == (
        True,
        "nothing to insert",
    )
    assert get_table(db_session_obj, models.Watchlist).empty


def test_create_table_heterogeneous_keys(db_session_obj):
    info_list = [
        {"userId": 1, "ticker": "A"},
        {"ticker": "B", "shortName": "Bee"},
        {"userId": 2, "ticker": "C", "shortName": "Cee"},
    ]
    assert create_table(db_session_obj, models.Watchlist, info_list) == (True, "ok")
    result_df = get_table(db_session_obj, models.Watchlist, order_by_list=["ticker"])
    assert list(result_df.ticker) == ["A", "B", "C"]
    #: missing keys -> column default (NULL), ids autoincremented
    assert pd.isna(result_df.loc[0, "shortName"])
    assert pd.isna(result_df.loc[1, "userId"])
    assert result_df.id.notna().all() and result_df.id.is_unique


def test_create_table_error_rolls_back_and_session_usable(db_session_obj):
    assert create_table(db_session_obj, models.Watchlist, [{"id": 1, "ticker": "A"}])[0]
    #: duplicated primary key -> IntegrityError, whole batch rolled back
    created, msg = create_table(
        db_session_obj,
        models.Watchlist,
        [{"id": 2, "ticker": "B"}, {"id": 1, "ticker": "dup"}],
    )
    assert created is False
    assert msg == "IntegrityError"
    #: session still usable
    assert create_table(db_session_obj, models.Watchlist, [{"id": 3, "ticker": "C"}])[0]
    result_df = get_table(db_session_obj, models.Watchlist, order_by_list=["id"])
    assert list(result_df.id) == [1, 3]


def test_create_table_rejects_unknown_columns(db_session_obj):
    info_list = [
        {"userId": 1, "ticker": "A"},
        {"userId": 2, "ticker": "B", "bogus": 1},
    ]
    assert create_table(db_session_obj, models.Watchlist, info_list) == (
        False,
        "UnknownColumn",
    )
    #: nothing inserted, not even the valid row
    assert get_table(db_session_obj, models.Watchlist).empty
    assert create_record(db_session_obj, models.Watchlist, {"tickerr": "typo"}) is False
    #: session still usable
    assert create_table(db_session_obj, models.Watchlist, info_list[:1]) == (
        True,
        "ok",
    )


def test_crud_never_calls_close_all():
    assert "close_all" not in inspect.getsource(crud)


#########################
#### create_record ######
#########################
def test_create_record(db_session_obj):
    data_simulation_obj = schemas.DataSimulationEVCreate(
        idRunEv="1",
        ticker="TEST",
        name="Test Company",
        year=2023,
        revenues=100.0,
        costs=50.0,
        ebit=50.0,
        depreciation=10.0,
        ebitda=60.0,
        capex=5.0,
        currentAssets=20.0,
        currentLiabilities=10.0,
        deltaCcn=10.0,
        taxRate=0.2,
        rocIncr=0.15,
        plowbackRatio=0.5,
        growthRate=0.05,
        fcf=40.0,
    )
    assert (
        create_record(
            db_session_obj, models.DataSimulationEV, data_simulation_obj.__dict__
        )
        is True
    )
    result_df = get_table(db_session_obj, models.DataSimulationEV)
    assert result_df.shape[0] == 1
    assert result_df.iloc[0]["ticker"] == "TEST"
    assert result_df.iloc[0]["idRunEv"] == "1"
    assert result_df.iloc[0]["name"] == "Test Company"


def test_create_record_failure_returns_false(db_session_obj):
    assert create_record(db_session_obj, models.Watchlist, {"id": 1, "ticker": "A"})
    assert (
        create_record(db_session_obj, models.Watchlist, {"id": 1, "ticker": "B"})
        is False
    )
    assert get_table(db_session_obj, models.Watchlist).shape[0] == 1


#########################
#### filters ############
#########################
def test_filter_in_and_empty_list(watchlist_session_obj):
    in_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"ticker": ["AAPL", "x"]}
    )
    assert list(in_df.ticker) == ["AAPL"]
    for value in (("AAPL", "boh"), {"AAPL", "boh"}, ["AAPL", "boh"]):
        assert (
            get_table(
                watchlist_session_obj, models.Watchlist, filter_dict={"ticker": value}
            ).shape[0]
            == 3
        )
    empty_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"ticker": []}
    )
    assert empty_df.empty
    assert list(empty_df.columns) == _column_name_list(models.Watchlist)


def test_filter_none_is_null(watchlist_session_obj):
    null_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"shortName": None}
    )
    assert list(null_df.ticker) == ["AAPL"]


def test_filter_multiple_columns_and(watchlist_session_obj):
    result_df = get_table(
        watchlist_session_obj,
        models.Watchlist,
        filter_dict={"userId": 123, "ticker": "boh"},
    )
    assert result_df.shape[0] == 1


def test_filter_unknown_column_raises(watchlist_session_obj):
    with pytest.raises(ValueError):
        get_table(watchlist_session_obj, models.Watchlist, filter_dict={"nope": 1})
    with pytest.raises(ValueError):
        get_table(watchlist_session_obj, models.Watchlist, order_by_list=["-nope"])
    with pytest.raises(ValueError):
        get_latest(watchlist_session_obj, models.Trades, group_by_list=["nope"])
    with pytest.raises(ValueError):
        delete_record(watchlist_session_obj, models.Watchlist, {"nope": 1})


@pytest.mark.parametrize("value", INJECTION_VALUE_LIST)
def test_filter_values_are_plain_data(watchlist_session_obj, value):
    result_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"ticker": value}
    )
    assert result_df.empty
    assert get_latest(
        watchlist_session_obj,
        models.Trades,
        filter_dict={"ticker": value},
    ).empty
    assert (
        delete_record(watchlist_session_obj, models.Watchlist, {"ticker": value}) == 0
    )
    assert get_table(watchlist_session_obj, models.Watchlist).shape[0] == 3
    #: stored as data and found back verbatim
    assert create_record(
        watchlist_session_obj, models.Watchlist, {"userId": 7, "ticker": value}
    )
    found_df = get_table(
        watchlist_session_obj, models.Watchlist, filter_dict={"ticker": value}
    )
    assert list(found_df.ticker) == [value]


#########################
#### get_table ##########
#########################
@pytest.mark.parametrize(
    "model",
    [
        models.Watchlist,
        models.Trades,
        models.StocksSimulationEV,
        models.DataSimulationEV,
        models.Users,
    ],
)
def test_get_table_empty_has_columns(db_session_obj, model):
    result_df = get_table(db_session_obj, model)
    assert result_df.empty
    assert list(result_df.columns) == _column_name_list(model)
    latest_df = (
        get_latest(db_session_obj, model)
        if "analysisDate" in result_df.columns
        else None
    )
    if latest_df is not None:
        assert latest_df.empty
        assert list(latest_df.columns) == _column_name_list(model)


def test_get_table_order_and_limit(db_session_obj):
    info_list = [
        {"userId": user_id, "ticker": ticker}
        for user_id, ticker in [(1, "B"), (2, "A"), (1, "A"), (2, "C")]
    ]
    create_table(db_session_obj, models.Watchlist, info_list)
    asc_df = get_table(db_session_obj, models.Watchlist, order_by_list=["ticker"])
    assert list(asc_df.ticker) == ["A", "A", "B", "C"]
    desc_df = get_table(
        db_session_obj, models.Watchlist, order_by_list=["-userId", "ticker"]
    )
    assert list(zip(desc_df.userId, desc_df.ticker)) == [
        (2, "A"),
        (2, "C"),
        (1, "A"),
        (1, "B"),
    ]
    limit_df = get_table(
        db_session_obj, models.Watchlist, order_by_list=["-ticker"], limit=2
    )
    assert list(limit_df.ticker) == ["C", "B"]
    assert get_table(db_session_obj, models.Watchlist, limit=1).shape[0] == 1
    assert get_table(db_session_obj, models.Watchlist, limit=0).empty


#########################
#### get_latest #########
#########################
def _random_trade_list(rng_obj, n_rows: int) -> list:
    base_dt = datetime(2026, 1, 1, 10, 0, 0)
    ticker_array = rng_obj.choice(["AAA", "BBB", "CCC", "DDD"], size=n_rows)
    indicator_array = rng_obj.choice(["RSI", "MFI", "RET"], size=n_rows)
    #: few distinct dates -> many ties on the max
    day_array = rng_obj.integers(0, 4, size=n_rows)
    return [
        {
            "ticker": str(ticker),
            "shortName": f"name {ticker}",
            "indicator": str(indicator),
            "analysisDate": base_dt + timedelta(days=int(day)),
            "tradeDate": date(2025, 1, 1) + timedelta(days=int(i)),
            "trade": "buy",
            "tradePrice": float(i),
        }
        for i, (ticker, indicator, day) in enumerate(
            zip(ticker_array, indicator_array, day_array)
        )
    ]


def _reference_latest(
    all_df: pd.DataFrame, group_by_list: list, order_column: str
) -> pd.DataFrame:
    max_df = all_df.groupby(group_by_list, as_index=False).agg({order_column: "max"})
    return pd.merge(all_df, max_df, how="inner", on=group_by_list + [order_column])


def _sorted_ids(data_df: pd.DataFrame) -> list:
    return sorted(int(value) for value in data_df["id"])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("group_by_list", [["ticker"], ["ticker", "indicator"]])
def test_get_latest_matches_pandas_reference(db_session_obj, seed, group_by_list):
    rng_obj = np.random.default_rng(seed)
    create_table(db_session_obj, models.Trades, _random_trade_list(rng_obj, 80))
    all_df = get_table(db_session_obj, models.Trades)
    reference_df = _reference_latest(all_df, group_by_list, "analysisDate")
    latest_df = get_latest(db_session_obj, models.Trades, group_by_list=group_by_list)
    assert list(latest_df.columns) == list(all_df.columns)
    assert _sorted_ids(latest_df) == _sorted_ids(reference_df)
    #: ties kept: the reference has more rows than groups in these data
    assert latest_df.shape[0] >= all_df.groupby(group_by_list).ngroups
    #: with a filter: reference computed on the pre-filtered rows
    filtered_df = all_df.loc[all_df.indicator.isin(["RSI", "RET"])]
    reference_filtered_df = _reference_latest(
        filtered_df, group_by_list, "analysisDate"
    )
    latest_filtered_df = get_latest(
        db_session_obj,
        models.Trades,
        group_by_list=group_by_list,
        filter_dict={"indicator": ["RSI", "RET"]},
    )
    assert _sorted_ids(latest_filtered_df) == _sorted_ids(reference_filtered_df)


def test_get_latest_ties_and_filter_before_max(db_session_obj):
    old_dt = datetime(2026, 1, 1)
    new_dt = datetime(2026, 6, 1)
    info_list = [
        {"ticker": "A", "indicator": "RSI", "analysisDate": old_dt},
        {"ticker": "A", "indicator": "RSI", "analysisDate": new_dt},
        {"ticker": "A", "indicator": "MFI", "analysisDate": new_dt},
        {"ticker": "B", "indicator": "RSI", "analysisDate": old_dt},
        {"ticker": "B", "indicator": "MFI", "analysisDate": new_dt},
    ]
    create_table(db_session_obj, models.Trades, info_list)
    latest_df = get_latest(db_session_obj, models.Trades)
    assert _sorted_ids(latest_df) == [2, 3, 5]
    #: filter applied before the max: B/RSI's latest is the old row
    rsi_df = get_latest(db_session_obj, models.Trades, filter_dict={"indicator": "RSI"})
    assert _sorted_ids(rsi_df) == [2, 4]
    #: other order column
    latest_id_df = get_latest(db_session_obj, models.Trades, order_column="id")
    assert _sorted_ids(latest_id_df) == [3, 5]


def test_get_latest_null_group_key_excluded(db_session_obj):
    """Documents behaviour: SQL ``=`` never matches NULL group keys, while
    pandas ``groupby`` drops NaN keys too, so both exclude them."""
    create_table(
        db_session_obj,
        models.Trades,
        [
            {"ticker": None, "analysisDate": datetime(2026, 1, 1)},
            {"ticker": "A", "analysisDate": datetime(2026, 1, 1)},
        ],
    )
    latest_df = get_latest(db_session_obj, models.Trades)
    assert list(latest_df.ticker) == ["A"]


#########################
#### delete_record ######
#########################
def test_delete_record(watchlist_session_obj):
    deleted = delete_record(
        watchlist_session_obj, models.Watchlist, {"userId": 123, "ticker": "boh"}
    )
    assert deleted == 1
    remaining_df = get_table(watchlist_session_obj, models.Watchlist)
    assert sorted(zip(remaining_df.userId, remaining_df.ticker)) == [
        (123, "AAPL"),
        (999, "boh"),
    ]
    assert delete_record(watchlist_session_obj, models.Watchlist, {"userId": 1}) == 0
    assert (
        delete_record(watchlist_session_obj, models.Watchlist, {"userId": [123, 999]})
        == 2
    )
    assert get_table(watchlist_session_obj, models.Watchlist).empty


@pytest.mark.parametrize("filter_dict", [None, {}])
def test_delete_record_requires_filter(watchlist_session_obj, filter_dict):
    with pytest.raises(ValueError):
        delete_record(watchlist_session_obj, models.Watchlist, filter_dict)
    assert get_table(watchlist_session_obj, models.Watchlist).shape[0] == 3


def test_delete_record_empty_in_list_deletes_nothing(watchlist_session_obj):
    assert delete_record(watchlist_session_obj, models.Watchlist, {"ticker": []}) == 0
    assert get_table(watchlist_session_obj, models.Watchlist).shape[0] == 3
