"""Out-of-sample results through the services: full backtest, signal update,
batch, CLI and CSV backup, on a temporary SQLite DB with synthetic prices."""

import ast
import inspect
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from click.testing import CliRunner

import market_valuation
from market_valuation import batch_backtest, cli, cmd_cli
from market_valuation.db import models, schemas
from market_valuation.db import utils as db_utils
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.database import Base
from market_valuation.db.main import get_db

from .conftest import make_prices_df

TICKER = "TEST"
PRICES_DF = make_prices_df(600, seed=4)
STRATEGY_DICT = {
    "RSI": (models.StocksSimulationRSIMFI, "maxStrategyRetRSI"),
    "MFI": (models.StocksSimulationRSIMFI, "maxStrategyRetMFI"),
    "RET": (models.StocksSimulationRetDistribution, "retStrategy"),
    "EW": (models.StocksSimulationElliottWaves, "maxStrategyRetEW"),
}
MODEL_LIST = list(dict.fromkeys(model for model, _ in STRATEGY_DICT.values()))
PARAMETER_DICT = {
    models.StocksSimulationRSIMFI: [
        "daysRSI",
        "buyLevelRSI",
        "sellLevelRSI",
        "daysMFI",
        "buyLevelMFI",
        "sellLevelMFI",
    ],
    models.StocksSimulationRetDistribution: [
        "buyLevel",
        "buyFrequency",
        "sellLevel",
        "sellFrequency",
    ],
    models.StocksSimulationElliottWaves: [
        "window_peak_through",
        "percEndOfTargetWave2",
        "percEndOfTargetWave4",
        "horizonDistribution",
    ],
}


def _read(model) -> pd.DataFrame:
    with get_db() as db_session:
        return get_table(db_session, model, order_by_list=["id"])


def _insert(model, row_dict_list: list[dict]) -> None:
    with get_db() as db_session:
        assert create_table(db_session, model, row_dict_list)[0]


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


def _oos_column_list(model) -> list[str]:
    return [
        column_obj.name
        for column_obj in model.__table__.columns
        if "OOS" in column_obj.name or column_obj.name == "oosStartDate"
    ]


class _FakeCompany:
    prices_df = PRICES_DF

    def __init__(self, gateway=None, ticker=None):
        self.ticker = ticker or TICKER

    def find_ticker(self, company=None, country=None) -> pd.DataFrame:
        return pd.DataFrame({"symbol": [TICKER], "shortname": ["Test Co"]})

    def get_historical_prices(self, *args, **kwargs) -> pd.DataFrame:
        return self.prices_df.copy()


@pytest.fixture
def fake_company_class(engine_obj, no_network, monkeypatch):
    """No fair value (as for an ETF), prices that a test can replace."""

    class _Company(_FakeCompany):
        pass

    for module_obj in (cmd_cli, cli, batch_backtest):
        monkeypatch.setattr(module_obj, "Company", _Company)
        monkeypatch.setattr(module_obj, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(cmd_cli, "compute_fair_value", lambda **kwargs: {})
    return _Company


#########################
#### Update of signals ##
#########################
def test_update_reuses_parameters_and_split(fake_company_class):
    cmd_cli.backtest_all(TICKER, user_id=1)
    #: 40 new sessions, prices so far unchanged
    longer_df = pd.concat(
        [PRICES_DF, make_prices_df(640, seed=9).iloc[600:]], ignore_index=True
    )
    fake_company_class.prices_df = longer_df
    cmd_cli.update_all(user_id=1, ticker=TICKER, fair_value=False)
    split_date = PRICES_DF["date"].iloc[420]
    expected_buy_hold = (
        longer_df["low"].iloc[-1] / (longer_df["high"].iloc[420] * 1.001) - 1
    )
    for model in MODEL_LIST:
        result_df = _read(model)
        assert len(result_df) == 2
        for name in PARAMETER_DICT[model]:
            assert result_df[name].iloc[0] == result_df[name].iloc[1], name
        assert [_as_date(value) for value in result_df["oosStartDate"]] == [
            _as_date(split_date)
        ] * 2
        assert result_df["retBuyHoldOOS"].iloc[1] == pytest.approx(expected_buy_hold)


def test_update_on_the_same_prices_equals_the_full_backtest(fake_company_class):
    """Same strategies, same units (RET is a fraction in both paths)."""
    cmd_cli.backtest_all(TICKER)
    cmd_cli.update_all(user_id=1, ticker=TICKER, fair_value=False)
    for model in MODEL_LIST:
        result_df = _read(model).drop(
            columns=["id", "userId", "analysisDate"], errors="ignore"
        )
        for name in result_df.columns:
            first, second = result_df[name].tolist()
            if isinstance(first, float):
                assert second == pytest.approx(first, nan_ok=True), (model, name)
            else:
                assert second == first or (pd.isna(first) and pd.isna(second)), name


def test_saved_returns_are_fractions_net_of_costs(fake_company_class):
    result_tuple = cmd_cli.backtest_all(TICKER)
    ret_dict = result_tuple[2]
    trades_df = _read(models.Trades)
    ret_trades_df = trades_df.loc[trades_df["indicator"] == "RET"].sort_values("id")
    #: cash account on the saved trades, whose prices are the market ones
    cash = 1.0
    price_dict = PRICES_DF.set_index("date")[["high", "low"]].to_dict("index")
    for row_obj in ret_trades_df.itertuples():
        side = "high" if row_obj.trade == "buy" else "low"
        market_price = price_dict[_as_date(row_obj.tradeDate)][side]
        assert row_obj.tradePrice == pytest.approx(market_price)
        if row_obj.trade == "buy":
            cash /= row_obj.tradePrice * 1.001
        else:
            cash *= row_obj.tradePrice * 0.999
    if ret_trades_df["trade"].iloc[-1] == "buy":
        cash *= PRICES_DF["low"].iloc[-1]
    assert ret_dict["ret_strategy"] == pytest.approx(cash - 1)
    saved_series = _read(models.StocksSimulationRetDistribution)["retStrategy"]
    assert saved_series.tolist() == [ret_dict["ret_strategy"]]


def test_old_rows_without_split_keep_null(fake_company_class):
    cmd_cli.backtest_all(TICKER, user_id=1)
    with get_db() as db_session:
        for model in MODEL_LIST:
            db_session.query(model).update(dict.fromkeys(_oos_column_list(model)))
        db_session.commit()
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    message_obj.assert_not_called()
    for model in MODEL_LIST:
        result_df = _read(model)
        assert len(result_df) == 2
        assert result_df[_oos_column_list(model)].isna().all(axis=None)
    #: the strategies themselves are updated
    for model, ret_column in STRATEGY_DICT.values():
        assert _read(model)[ret_column].notna().all()


def test_update_when_yahoo_returns_less_history(fake_company_class):
    """Saved start after the last available price: every strategy is updated,
    without the out-of-sample result and in the same way."""
    cmd_cli.backtest_all(TICKER, user_id=1)
    fake_company_class.prices_df = PRICES_DF.iloc[:400]
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    message_obj.assert_not_called()
    for model, ret_column in STRATEGY_DICT.values():
        result_df = _read(model)
        assert len(result_df) == 2
        assert pd.notna(result_df[ret_column].iloc[1])
        result_name_list = [
            name for name in _oos_column_list(model) if name != "oosStartDate"
        ]
        assert result_df[result_name_list].iloc[1].isna().all()
        #: the split is kept for the next updates
        assert result_df["oosStartDate"].nunique(dropna=False) == 1
        assert result_df["oosStartDate"].notna().all()


def test_split_survives_a_temporarily_short_history(fake_company_class):
    """The parameters are still those chosen before the split: when the prices
    are back, the out-of-sample result must be back too."""
    cmd_cli.backtest_all(TICKER, user_id=1)
    for prices_df in (PRICES_DF.iloc[:400], PRICES_DF):
        fake_company_class.prices_df = prices_df
        cmd_cli.update_all(user_id=1, ticker=TICKER, fair_value=False)
    lost_list = [
        model.__tablename__
        for model in MODEL_LIST
        if _read(model)["oosStartDate"].isna().iloc[-1]
    ]
    assert lost_list == []
    #: the result is the one of the full backtest again
    for model in MODEL_LIST:
        result_df = _read(model)
        assert len(result_df) == 3
        for name in _oos_column_list(model):
            assert result_df[name].iloc[2] == (
                pytest.approx(result_df[name].iloc[0])
                if name != "oosStartDate"
                else result_df[name].iloc[0]
            )


def test_update_with_duplicated_dates(fake_company_class):
    """A superseded row of the same date changes nothing."""
    cmd_cli.backtest_all(TICKER, user_id=1)
    duplicated_df = pd.concat(
        [PRICES_DF.iloc[:420], PRICES_DF.iloc[419:]], ignore_index=True
    )
    duplicated_df.loc[419, ["high", "low", "close"]] *= 3
    fake_company_class.prices_df = duplicated_df
    cmd_cli.update_all(user_id=1, ticker=TICKER, fair_value=False)
    for model in MODEL_LIST:
        result_df = _read(model)
        for name in ["retBuyHoldOOS", *(c for m, c in STRATEGY_DICT.values())]:
            if name in result_df:
                first, second = result_df[name]
                assert second == pytest.approx(first), name


@pytest.mark.parametrize("n", [15, 40, 60, 100])
def test_short_history_gives_messages_not_crashes(fake_company_class, n):
    fake_company_class.prices_df = make_prices_df(n)
    result_tuple = cmd_cli.backtest_all(TICKER)
    assert len(result_tuple) == 4
    assert all(isinstance(result_dict, dict) for result_dict in result_tuple)


#########################
#### user_id ############
#########################
def test_user_is_null_by_default(fake_company_class):
    cmd_cli.backtest_all(TICKER)
    for model in (models.StocksSimulationRSIMFI, models.StocksSimulationElliottWaves):
        assert _read(model)["userId"].isna().all()


def test_no_default_user_id():
    """No public service or ``BackTesting`` assumes user 1."""
    from market_valuation.single_name.backtesting_strategy import BackTesting

    function_list = [
        function_obj
        for _, function_obj in inspect.getmembers(cmd_cli, inspect.isfunction)
    ]
    for function_obj in [*function_list, BackTesting.__init__]:
        parameter_obj = inspect.signature(function_obj).parameters.get("user_id")
        if parameter_obj is not None:
            assert parameter_obj.default in (None, inspect.Parameter.empty)
    source_dir = Path(market_valuation.__file__).parent
    for path in source_dir.rglob("*.py"):
        for node_obj in ast.walk(ast.parse(path.read_text())):
            if isinstance(node_obj, ast.keyword) and node_obj.arg == "user_id":
                assert not isinstance(node_obj.value, ast.Constant), path


#########################
#### CLI ################
#########################
@pytest.mark.parametrize(
    ("command", "function_name"),
    [
        (["backtest", "AAA"], "backtesting_rsi_mfi"),
        (["backtest", "AAA", "--indicator", "ret"], "backtesting_ret"),
        (
            ["backtest", "AAA", "--indicator", "elliott-waves"],
            "backtesting_elliott_waves",
        ),
        (["backtest_all", "AAA"], "backtest_all"),
    ],
)
def test_cli_backtest_has_no_user(monkeypatch, command, function_name):
    service_obj = mock.Mock()
    monkeypatch.setattr(cli, function_name, service_obj)
    result_obj = CliRunner().invoke(cli.company, command)
    assert result_obj.exit_code == 0, result_obj.output
    assert service_obj.call_count == 1
    assert "user_id" not in service_obj.call_args.kwargs


def test_favourites_command_removed():
    assert "backtest_all_my_fav" not in cli.company.commands
    result_obj = CliRunner().invoke(cli.company, ["backtest_all_my_fav"])
    assert result_obj.exit_code == 2
    assert "No such command" in result_obj.output


def test_cli_ret_without_trades(fake_company_class, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result_obj = CliRunner().invoke(
        cli.company,
        [
            "ret",
            "--buy-frequency",
            "SETTIMANALE",
            "--sell-frequency",
            "SETTIMANALE",
            "--",
            TICKER,
            "-100",
            "100",
        ],
    )
    assert result_obj.exception is None, repr(result_obj.exception)
    assert "#- n_trades: 0" in result_obj.output


#########################
#### Batch ##############
#########################
def test_batch_saves_each_analysis_once(fake_company_class):
    batch_date = date(2026, 12, 30)
    for _ in range(2):  # the second run skips the company
        batch_backtest.batch_backtest_all([TICKER], batch_date)
    for model in MODEL_LIST:
        result_df = _read(model)
        assert len(result_df) == 1
        assert result_df["oosStartDate"].notna().all()
        assert result_df["retBuyHoldOOS"].notna().all()
    assert len(_read(models.StocksAnalytics)) == 1
    assert len(_read(models.BatchProcess)) == 1
    trades_df = _read(models.Trades)
    assert not trades_df.duplicated(["indicator", "tradeDate", "trade"]).any()


def test_batch_date_is_today():
    tree_obj = ast.parse(Path(batch_backtest.__file__).read_text())
    call_list = [
        node_obj
        for node_obj in ast.walk(tree_obj)
        if isinstance(node_obj, ast.Call)
        and getattr(node_obj.func, "id", "") == "batch_backtest_all"
    ]
    assert len(call_list) == 1
    keyword_dict = {kw.arg: ast.unparse(kw.value) for kw in call_list[0].keywords}
    assert keyword_dict["batch_date"] == "date.today()"


#########################
#### CSV backup #########
#########################
def _round_trip(engine_obj, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    before_dict = {model: _read(model) for model in db_utils.DICT_TABLES}
    db_utils.create_back_up_db()
    Base.metadata.drop_all(bind=engine_obj)
    Base.metadata.create_all(bind=engine_obj)
    db_utils.create_db_from_csv(db_type="sqlite")
    for model, before_df in before_dict.items():
        pd.testing.assert_frame_equal(
            _read(model), before_df, check_dtype=False, obj=model.__tablename__
        )


def test_backup_covers_every_table_parents_first():
    table_list = [model.__tablename__ for model in db_utils.DICT_TABLES]
    assert set(table_list) == set(Base.metadata.tables)
    assert table_list.index("Users") < table_list.index("Lists")
    assert table_list.index("Lists") < table_list.index("Watchlist")


def test_backup_round_trip_with_and_without_out_of_sample(
    fake_company_class, engine_obj, tmp_path, monkeypatch
):
    """New row (no user) and old row (user, no out of sample) in each table:
    the integer columns with a NULL are written as floats in the CSV."""
    _insert(
        models.Users,
        [{"id": 1, "name": "u", "email": "u@x.it", "password": "h", "role": "user"}],
    )
    _insert(models.Lists, [{"id": 5, "userId": 1, "listName": "Mia"}])
    _insert(
        models.Watchlist,
        [
            {"userId": 1, "listId": 5, "ticker": "AAA", "shortName": "Aaa"},
            {"userId": 1, "listId": None, "ticker": "BBB", "shortName": "Bbb"},
        ],
    )
    cmd_cli.backtest_all(TICKER)
    for model in MODEL_LIST:
        row_dict = _read(model).drop(columns="id").iloc[0].to_dict()
        row_dict |= dict.fromkeys(_oos_column_list(model))
        if "userId" in row_dict:
            row_dict["userId"] = 1
        row_dict = {k: None if pd.isna(v) else v for k, v in row_dict.items()}
        _insert(model, [row_dict])
    _round_trip(engine_obj, tmp_path, monkeypatch)


#: Always written by the application
REQUIRED_SET = {"id", "ticker", "analysisDate", "indicator", "trade", "year", "name"}
RESULT_MODEL_LIST = [
    models.StocksAnalytics,
    models.StocksSimulationEV,
    models.DataSimulationEV,
    models.Trades,
    *MODEL_LIST,
]


def _full_row_dict(model) -> dict:
    """A distinct, non-trivial value in every column."""
    return {
        column_obj.name: {
            int: 100 + i,
            float: -1 / (i + 3),
            str: f"s{i}",
            date: date(2026, 1, 1 + i % 28),
            datetime: datetime(2026, 1, 1 + i % 28, 3, 4, 5, 678901),
        }[column_obj.type.python_type]
        for i, column_obj in enumerate(model.__table__.columns)
        if column_obj.name != "id"
    }


@pytest.mark.parametrize("model", RESULT_MODEL_LIST, ids=lambda m: m.__tablename__)
def test_backup_round_trip_of_missing_values(engine_obj, tmp_path, monkeypatch, model):
    """A full row and one with every optional column NULL. Together they make
    pandas write the integers as "12.0"."""
    full_dict = _full_row_dict(model)
    null_dict = {
        name: value if name in REQUIRED_SET - {"name"} else None
        for name, value in full_dict.items()
    }
    _insert(model, [full_dict, null_dict])
    if any(c.type.python_type is int for c in model.__table__.columns[1:]):
        integer_name_list = [
            c.name
            for c in model.__table__.columns
            if c.type.python_type is int and c.name not in REQUIRED_SET
        ]
        csv_text = _read(model).to_csv(index=False)
        for name in integer_name_list:
            assert f"{full_dict[name]}.0" in csv_text
    _round_trip(engine_obj, tmp_path, monkeypatch)


@pytest.mark.parametrize("model", RESULT_MODEL_LIST, ids=lambda m: m.__tablename__)
def test_restore_keeps_every_column(model):
    schema_obj = db_utils.DICT_TABLES[model]["schema"]
    column_set = {column_obj.name for column_obj in model.__table__.columns}
    assert column_set == set(schema_obj.model_fields)


@pytest.mark.parametrize(
    "model",
    [*RESULT_MODEL_LIST, models.Watchlist],
    ids=lambda m: m.__tablename__,
)
def test_restore_missing_names(engine_obj, tmp_path, monkeypatch, model):
    """Name of the company missing: NULL, not an empty string."""
    name = "shortName" if hasattr(model, "shortName") else "name"
    row_dict = _full_row_dict(model)
    _insert(model, [row_dict, {**row_dict, name: None}])
    _round_trip(engine_obj, tmp_path, monkeypatch)
    assert _read(model)[name].isna().tolist() == [False, True]


def test_backup_round_trip_of_ret_without_trades(
    fake_company_class, engine_obj, tmp_path, monkeypatch
):
    """Real records of an update without trades."""
    _insert(
        models.StocksSimulationRetDistribution,
        [
            {
                "ticker": TICKER,
                "shortName": "Test Co",
                "analysisDate": datetime(2026, 1, 1),
                "buyLevel": -100.0,
                "buyFrequency": "SETTIMANALE",
                "sellLevel": 100.0,
                "sellFrequency": "SETTIMANALE",
                "oosStartDate": PRICES_DF["date"].iloc[420],
            }
        ],
    )
    cmd_cli.update_all(user_id=1, ticker=TICKER, fair_value=False)
    saved_series = _read(models.StocksSimulationRetDistribution).iloc[1]
    assert saved_series["nTrades"] == 0 and saved_series["nTradeOOSRET"] == 0
    assert saved_series["retStrategyOOSRET"] == 0.0
    name_list = ["lastTradeDate", "lastTradePrice", "suggestion"]
    assert saved_series[name_list].isna().all()
    _round_trip(engine_obj, tmp_path, monkeypatch)
    restored_series = _read(models.StocksSimulationRetDistribution).iloc[1]
    assert restored_series[name_list].isna().all()


def test_restore_schemas_have_the_out_of_sample_fields():
    for model in MODEL_LIST:
        schema_obj = getattr(schemas, model.__tablename__)
        assert set(_oos_column_list(model)) <= set(schema_obj.model_fields)
        assert {c.name for c in model.__table__.columns} == set(schema_obj.model_fields)


def test_restore_fair_value_without_pe(engine_obj, tmp_path, monkeypatch):
    """P/E missing on Yahoo is saved as NULL (loss-making companies)."""
    row_dict = {}
    for column_obj in models.StocksSimulationEV.__table__.columns:
        python_type = column_obj.type.python_type
        row_dict[column_obj.name] = {
            int: 1,
            float: 1.5,
            str: "x",
            date: date(2026, 1, 2),
            datetime: datetime(2026, 1, 2, 3, 4),
        }[python_type]
    row_dict |= {"userId": None, "pe": None, "forwardPe": None}
    _insert(models.StocksSimulationEV, [row_dict])
    _round_trip(engine_obj, tmp_path, monkeypatch)
