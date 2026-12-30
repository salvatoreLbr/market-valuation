"""Lazy DB selection of ``get_engine()``: ``MV_DATABASE_URL`` > [db] secrets >
local SQLite file in cwd. Fake credentials only, never connected to; every
fallback test runs in its own ``tmp_path`` (never in the repository)."""

import json
import os
import subprocess
import sys
import textwrap
import threading
from datetime import datetime
from unittest import mock

import pandas as pd
import pytest
import sqlalchemy
from sqlalchemy import text

from market_valuation import cmd_cli
from market_valuation.config import POSTGRES_URL_PREFIX, Config
from market_valuation.db import database as db_database
from market_valuation.db import main as db_main
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_latest, get_table
from market_valuation.db.gateway import DBGateway

from .conftest import make_prices_df
from .test_gateway_update_all import TICKER, _FakeCompany, _seed_previous_analyses

FAKE_CONFIG_DICT = {
    "DATABASE_USER": "fake_user",
    "DATABASE_PSW": "fake-psw",
    "DATABASE_SERVER": "fake-host.invalid:5432",
    "DATABASE_NAME": "fake_db",
}
SECRET_LIST = ["fake-psw", "fake_user", "fake_db", "env-psw", "env_user"]
EXPECTED_TABLE_SET = {
    "BatchProcess",
    "Lists",
    "StocksAnalytics",
    "StocksSimulationEV",
    "DataSimulationEV",
    "StocksSimulationElliottWaves",
    "StocksSimulationRetDistribution",
    "StocksSimulationRSIMFI",
    "Trades",
    "Users",
    "Watchlist",
}


@pytest.fixture
def fresh_state(monkeypatch, tmp_path):
    """No engine, no env URL, cwd in ``tmp_path``. Yields the local DB path."""
    db_database._engine_obj = None
    db_database._session_factory_obj = None
    monkeypatch.delenv(db_database.DATABASE_URL_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    yield tmp_path / db_database.LOCAL_DB_FILENAME
    engine_obj = db_database._engine_obj
    if engine_obj is not None and hasattr(engine_obj, "dispose"):
        engine_obj.dispose()
    db_database._engine_obj = None
    db_database._session_factory_obj = None


@pytest.fixture
def local_engine_obj(fresh_state, monkeypatch):
    """Engine created by the real fallback (empty config)."""
    monkeypatch.setattr(db_database, "get_config", lambda: Config())
    return db_database.get_engine()


def _reset_engine() -> None:
    db_database._engine_obj.dispose()
    db_database._engine_obj = None
    db_database._session_factory_obj = None


def _clean_env_dict() -> dict:
    return {k: v for k, v in os.environ.items() if k != db_database.DATABASE_URL_ENV}


#########################
#### Precedence #########
#########################
def test_local_db_path_is_cwd(fresh_state, tmp_path):
    assert db_database.local_db_path() == tmp_path / "local_market_valuation.db"


def test_env_beats_secrets(fresh_state, monkeypatch, capsys):
    monkeypatch.setenv(
        db_database.DATABASE_URL_ENV, "postgresql://env_user:env-psw@env-host/env_db"
    )
    monkeypatch.setattr(db_database, "get_config", lambda: Config(**FAKE_CONFIG_DICT))
    create_engine_mock_obj = mock.Mock(return_value=mock.Mock())
    monkeypatch.setattr(db_database, "create_engine", create_engine_mock_obj)
    db_database.get_engine()
    create_engine_mock_obj.assert_called_once_with(
        "postgresql+psycopg2://env_user:env-psw@env-host/env_db",
        pool_pre_ping=True,
    )
    assert not fresh_state.exists()
    out = capsys.readouterr().out
    for secret in SECRET_LIST:
        assert secret not in out


@pytest.mark.parametrize(
    "url", ["postgres://u:p@h/d", "postgresql://u:p@h:5432/d?sslmode=require"]
)
def test_env_postgres_url_gets_psycopg2(fresh_state, monkeypatch, url):
    monkeypatch.setenv(db_database.DATABASE_URL_ENV, url)
    monkeypatch.setattr(db_database, "get_config", lambda: Config())
    engine_obj = db_database.get_engine()  # real, lazy: no connection
    assert engine_obj.dialect.driver == "psycopg2"
    assert engine_obj.url.drivername == "postgresql+psycopg2"
    assert not fresh_state.exists()


def test_env_sqlite_url_used_as_is(fresh_state, monkeypatch, tmp_path):
    url = f"sqlite:///{tmp_path / 'env.db'}"
    monkeypatch.setenv(db_database.DATABASE_URL_ENV, url)
    monkeypatch.setattr(db_database, "get_config", lambda: Config(**FAKE_CONFIG_DICT))
    create_engine_mock_obj = mock.Mock(wraps=sqlalchemy.create_engine)
    monkeypatch.setattr(db_database, "create_engine", create_engine_mock_obj)
    engine_obj = db_database.get_engine()
    create_engine_mock_obj.assert_called_once_with(url, pool_pre_ping=True)
    assert str(engine_obj.url) == url
    #: env URL path does not create tables nor the local file
    assert sqlalchemy.inspect(engine_obj).get_table_names() == []
    assert not fresh_state.exists()


def test_secrets_beat_local(fresh_state, monkeypatch):
    config_obj = Config(**FAKE_CONFIG_DICT)
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    create_engine_mock_obj = mock.Mock(return_value=mock.Mock())
    monkeypatch.setattr(db_database, "create_engine", create_engine_mock_obj)
    db_database.get_engine()
    create_engine_mock_obj.assert_called_once_with(
        config_obj.DATABASE_URL, pool_pre_ping=True
    )
    (url,), _ = create_engine_mock_obj.call_args
    assert url.startswith(POSTGRES_URL_PREFIX)
    assert not fresh_state.exists()


def test_empty_env_var_is_ignored(fresh_state, monkeypatch):
    monkeypatch.setenv(db_database.DATABASE_URL_ENV, "")
    monkeypatch.setattr(db_database, "get_config", lambda: Config())
    engine_obj = db_database.get_engine()
    assert engine_obj.url.database == str(fresh_state)
    assert fresh_state.exists()


def test_set_engine_bypasses_selection(fresh_state, monkeypatch):
    get_config_mock_obj = mock.Mock(return_value=Config())
    monkeypatch.setattr(db_database, "get_config", get_config_mock_obj)
    engine_obj = sqlalchemy.create_engine("sqlite://")
    db_database.set_engine(engine_obj)
    assert db_database.get_engine() is engine_obj
    get_config_mock_obj.assert_not_called()
    assert not fresh_state.exists()


#########################
#### Local file #########
#########################
def test_local_file_created_with_all_tables(local_engine_obj, fresh_state):
    assert fresh_state.exists()
    assert local_engine_obj.url.database == str(fresh_state)
    table_set = set(sqlalchemy.inspect(local_engine_obj).get_table_names())
    assert table_set == EXPECTED_TABLE_SET
    assert len(table_set) == 11
    assert db_database.get_engine() is local_engine_obj


def test_local_message_printed_once_with_path(fresh_state, monkeypatch, capsys):
    #: credentials present but server missing -> still local
    monkeypatch.setattr(
        db_database,
        "get_config",
        lambda: Config(**{**FAKE_CONFIG_DICT, "DATABASE_SERVER": ""}),
    )
    db_database.get_engine()
    db_database.get_engine()
    out = capsys.readouterr().out
    expected = f"Database non configurato: uso il database locale {fresh_state}"
    assert out.count(expected) == 1
    for secret in SECRET_LIST:
        assert secret not in out


def test_local_db_reused_by_new_engine(local_engine_obj, fresh_state, monkeypatch):
    with db_main.get_db() as db_session:
        created, _ = create_table(
            db_session,
            models.Users,
            [{"name": "A", "email": "a@x.it", "password": "p", "role": "user"}],
        )
        assert created
    _reset_engine()
    new_engine_obj = db_database.get_engine()  # create_all on existing file
    assert new_engine_obj is not local_engine_obj
    with db_main.get_db() as db_session:
        users_df = get_table(db_session, models.Users)
    assert list(users_df.email) == ["a@x.it"]


def test_local_db_reused_by_other_process(local_engine_obj, fresh_state, tmp_path):
    with db_main.get_db() as db_session:
        assert create_table(
            db_session,
            models.Users,
            [{"name": "B", "email": "b@x.it", "password": "p", "role": "user"}],
        )[0]
    _reset_engine()
    script = textwrap.dedent(
        """
        import json, socket
        def blocked(*a, **k):
            raise AssertionError("network")
        socket.socket.connect = blocked
        socket.create_connection = blocked
        from market_valuation.config import Config
        from market_valuation.db import database
        database.get_config = lambda: Config()
        from market_valuation.db import main, models
        from market_valuation.db.crud import create_table, get_table
        with main.get_db() as s:
            create_table(s, models.Users, [{"name": "C", "email": "c@x.it"}])
            emails = sorted(get_table(s, models.Users).email)
        print(json.dumps({"emails": emails, "url": database.get_engine().url.database}))
        """
    )
    result_obj = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_clean_env_dict(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result_obj.returncode == 0, result_obj.stderr
    result_dict = json.loads(result_obj.stdout.strip().splitlines()[-1])
    assert result_dict["emails"] == ["b@x.it", "c@x.it"]
    assert result_dict["url"] == str(fresh_state)
    #: the parent sees the row written by the child
    with db_main.get_db() as db_session:
        assert sorted(get_table(db_session, models.Users).email) == [
            "b@x.it",
            "c@x.it",
        ]


def test_local_session_from_another_thread(local_engine_obj):
    """Connection opened in the main thread, reused in another one."""
    with db_main.get_db() as db_session:
        assert db_session.execute(text("select 1")).scalar() == 1
    error_list = []

    def _worker():
        try:
            with db_main.get_db() as db_session:
                create_table(db_session, models.Users, [{"name": "T", "email": "t"}])
                error_list.append(get_table(db_session, models.Users).shape[0])
        except Exception as e:  # noqa: BLE001
            error_list.append(e)

    thread_obj = threading.Thread(target=_worker)
    thread_obj.start()
    thread_obj.join(30)
    assert error_list == [1]


def test_import_creates_no_engine_nor_file(tmp_path):
    script = textwrap.dedent(
        """
        import json
        import market_valuation.cmd_cli, market_valuation.db.main
        import market_valuation.db.gateway, market_valuation.db.crud
        import market_valuation.db.models
        from market_valuation.db import database
        print(json.dumps({"engine_none": database._engine_obj is None,
                          "factory_none": database._session_factory_obj is None}))
        """
    )
    result_obj = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_clean_env_dict(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result_obj.returncode == 0, result_obj.stderr
    result_dict = json.loads(result_obj.stdout.strip().splitlines()[-1])
    assert result_dict == {"engine_none": True, "factory_none": True}
    assert "Database non configurato" not in result_obj.stdout
    assert not (tmp_path / db_database.LOCAL_DB_FILENAME).exists()


#########################
#### End to end #########
#########################
def test_get_db_crud_end_to_end(local_engine_obj):
    record_list = [
        {
            "ticker": ticker,
            "shortName": f"{ticker} Co",
            "analysisDate": analysis_date,
            "buyLevel": buy_level,
        }
        for ticker, analysis_date, buy_level in (
            ("AAA", datetime(2026, 1, 1), -1.0),
            ("AAA", datetime(2026, 6, 1), -0.5),
            ("BBB", datetime(2026, 3, 1), -2.0),
        )
    ]
    with db_main.get_db() as db_session:
        assert create_table(
            db_session, models.StocksSimulationRetDistribution, record_list
        )[0]
    with db_main.get_db() as db_session:
        aaa_df = get_table(
            db_session,
            models.StocksSimulationRetDistribution,
            filter_dict={"ticker": "AAA"},
            order_by_list=["-analysisDate"],
        )
        latest_df = get_latest(db_session, models.StocksSimulationRetDistribution)
    assert list(aaa_df.buyLevel) == [-0.5, -1.0]
    latest_df = latest_df.sort_values("ticker").reset_index(drop=True)
    assert list(latest_df.ticker) == ["AAA", "BBB"]
    assert list(latest_df.buyLevel) == [-0.5, -2.0]


def test_update_all_on_local_db(local_engine_obj, fresh_state, monkeypatch, no_network):
    prices_df = make_prices_df(500)
    _seed_previous_analyses()
    monkeypatch.setattr(cmd_cli, "YahooQueryAdapter", lambda: None)
    monkeypatch.setattr(
        cmd_cli,
        "Company",
        lambda gateway, ticker: _FakeCompany(ticker=ticker, prices_df=prices_df),
    )
    message_obj = mock.Mock()
    cmd_cli.update_all(
        user_id=1, ticker=TICKER, fair_value=False, message_callback=message_obj
    )
    message_obj.assert_not_called()
    with db_main.get_db() as db_session:
        assert db_session.get_bind().url.database == str(fresh_state)
        trades_df = get_table(db_session, models.Trades)
        rsi_df = get_table(db_session, models.StocksSimulationRSIMFI)
        ret_df = get_table(db_session, models.StocksSimulationRetDistribution)
        ew_df = get_table(db_session, models.StocksSimulationElliottWaves)
    assert trades_df.shape[0] > 0
    assert set(trades_df.indicator) <= {"RSI", "MFI", "RET", "EW"}
    assert (rsi_df.shape[0], ret_df.shape[0], ew_df.shape[0]) == (3, 2, 2)
    latest_df = DBGateway().get_latest_by_ticker(models.StocksSimulationRSIMFI, TICKER)
    assert isinstance(latest_df, pd.DataFrame) and latest_df.shape[0] == 1
