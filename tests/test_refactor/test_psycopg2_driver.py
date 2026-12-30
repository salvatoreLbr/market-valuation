"""PostgreSQL URLs use the psycopg2 driver (SQLAlchemy 2.1 maps a bare
``postgresql://`` to psycopg 3, which is not installed) and ``get_engine``
falls back to a local SQLite file when no DB is configured. Fake credentials
only, never connected to."""

import subprocess
import sys
import textwrap
from unittest import mock

import pytest
from sqlalchemy.engine import make_url

from market_valuation import config as config_module
from market_valuation.config import (
    POSTGRES_URL_PREFIX,
    Config,
    with_psycopg2_driver,
)
from market_valuation.db import database as db_database

FAKE_CONFIG_DICT = {
    "DATABASE_USER": "fake_user",
    "DATABASE_PSW": "fake-psw",
    "DATABASE_SERVER": "fake-host.invalid:5432",
    "DATABASE_NAME": "fake_db",
}


#########################
#### Config URLs ########
#########################
def test_prefix_constant():
    assert POSTGRES_URL_PREFIX == "postgresql+psycopg2://"


def test_config_url_uses_psycopg2():
    url_obj = make_url(Config(**FAKE_CONFIG_DICT).DATABASE_URL)
    assert url_obj.drivername == "postgresql+psycopg2"
    assert url_obj.get_dialect().driver == "psycopg2"


def test_create_engine_does_not_import_psycopg3():
    """In a clean interpreter: create_engine on the config URLs (no connect)
    loads psycopg2 and never psycopg (v3), which would raise
    ModuleNotFoundError anyway."""
    script = textwrap.dedent(
        """
        import socket, sys
        def blocked(*a, **k):
            raise AssertionError("network")
        socket.socket.connect = blocked
        socket.create_connection = blocked
        from sqlalchemy import create_engine
        from market_valuation.config import Config
        config_obj = Config(
            DATABASE_USER="u", DATABASE_PSW="p",
            DATABASE_SERVER="fake-host.invalid:5432", DATABASE_NAME="d",
        )
        engine_obj = create_engine(config_obj.DATABASE_URL, pool_pre_ping=True)
        assert engine_obj.dialect.driver == "psycopg2", engine_obj.dialect.driver
        engine_obj.dispose()
        assert "psycopg2" in sys.modules
        assert "psycopg" not in sys.modules
        print("OK")
        """
    )
    result_obj = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result_obj.returncode == 0, result_obj.stderr
    assert result_obj.stdout.strip() == "OK"


def test_bare_postgresql_url_would_pick_psycopg3():
    """Documents the root cause: without the explicit driver SQLAlchemy 2.1
    resolves postgresql:// to psycopg (v3)."""
    assert make_url("postgresql://u:p@h/d").get_dialect().driver == "psycopg"


#########################
#### with_psycopg2_driver
#########################
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h:5432/d", "postgresql+psycopg2://u:p@h:5432/d"),
        ("postgres://u:p@h/d", "postgresql+psycopg2://u:p@h/d"),
        (
            "postgresql://h/d?sslmode=require",
            "postgresql+psycopg2://h/d?sslmode=require",
        ),
        ("postgresql://", "postgresql+psycopg2://"),
        ("", ""),
        ("sqlite:///x.db", "sqlite:///x.db"),
        ("sqlite://", "sqlite://"),
        ("postgresql+psycopg2://u:p@h/d", "postgresql+psycopg2://u:p@h/d"),
        ("postgresql+psycopg://u:p@h/d", "postgresql+psycopg://u:p@h/d"),
        ("postgresql+asyncpg://u:p@h/d", "postgresql+asyncpg://u:p@h/d"),
        ("mysql://u:p@h/d", "mysql://u:p@h/d"),
        #: only the prefix is rewritten, not inner occurrences
        ("sqlite:///postgresql://x", "sqlite:///postgresql://x"),
        #: case-sensitive and no whitespace stripping (left unchanged)
        ("POSTGRESQL://u@h/d", "POSTGRESQL://u@h/d"),
        (" postgresql://u@h/d", " postgresql://u@h/d"),
    ],
)
def test_with_psycopg2_driver(url, expected):
    assert with_psycopg2_driver(url) == expected


@pytest.mark.parametrize("password", ["p%40ss", "100%25", "a%%b", "p@ss%"])
def test_with_psycopg2_driver_keeps_percent(password):
    url = f"postgresql://u:{password}@h:5432/d"
    result = with_psycopg2_driver(url)
    assert result == f"postgresql+psycopg2://u:{password}@h:5432/d"


def test_with_psycopg2_driver_is_idempotent():
    once = with_psycopg2_driver("postgres://u:p@h/d")
    assert with_psycopg2_driver(once) == once


def test_rewritten_url_password_is_decoded_by_sqlalchemy():
    url_obj = make_url(with_psycopg2_driver("postgresql://u:p%40ss@h/d"))
    assert url_obj.password == "p@ss"
    assert url_obj.get_dialect().driver == "psycopg2"


#########################
#### is_db_configured ###
#########################
@pytest.mark.parametrize(
    ("override_dict", "expected"),
    [
        ({}, True),
        ({"DATABASE_PSW": ""}, True),  # password is not required
        ({"DATABASE_SERVER": ""}, False),
        ({"DATABASE_NAME": ""}, False),
        ({"DATABASE_USER": ""}, False),
    ],
)
def test_is_db_configured(override_dict, expected):
    assert Config(**{**FAKE_CONFIG_DICT, **override_dict}).is_db_configured is expected


def test_default_config_not_configured():
    assert Config().is_db_configured is False


#########################
#### get_engine #########
#########################
@pytest.fixture
def reset_engine_state(monkeypatch, tmp_path):
    """No engine yet, no ``MV_DATABASE_URL``, cwd in a temporary folder."""
    saved_tuple = (db_database._engine_obj, db_database._session_factory_obj)
    db_database._engine_obj = None
    db_database._session_factory_obj = None
    monkeypatch.delenv(db_database.DATABASE_URL_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    yield
    if db_database._engine_obj is not None and hasattr(
        db_database._engine_obj, "dispose"
    ):
        db_database._engine_obj.dispose()
    db_database._engine_obj, db_database._session_factory_obj = saved_tuple


@pytest.mark.parametrize(
    "config_obj",
    [
        Config(),
        Config(**{**FAKE_CONFIG_DICT, "DATABASE_SERVER": ""}),
        Config(**{**FAKE_CONFIG_DICT, "DATABASE_NAME": ""}),
        Config(**{**FAKE_CONFIG_DICT, "DATABASE_USER": ""}),
    ],
    ids=["empty", "no-server", "no-name", "no-user"],
)
def test_get_engine_unconfigured_uses_local_sqlite(
    reset_engine_state, monkeypatch, tmp_path, config_obj
):
    """No env URL and incomplete secrets: local SQLite file in cwd, cached."""
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    engine_obj = db_database.get_engine()
    assert engine_obj.dialect.name == "sqlite"
    assert engine_obj.url.database == str(tmp_path / db_database.LOCAL_DB_FILENAME)
    assert (tmp_path / db_database.LOCAL_DB_FILENAME).exists()
    #: cached: same engine on a second call
    assert db_database.get_engine() is engine_obj


def test_get_engine_local_message_has_no_credentials(
    reset_engine_state, monkeypatch, tmp_path, capsys
):
    config_obj = Config(**{**FAKE_CONFIG_DICT, "DATABASE_SERVER": ""})
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    db_database.get_engine()
    out = capsys.readouterr().out
    assert str(tmp_path / db_database.LOCAL_DB_FILENAME) in out
    for secret in ("fake-psw", "fake_user", "fake_db"):
        assert secret not in out


def test_get_engine_configured_uses_psycopg2_url(reset_engine_state, monkeypatch):
    config_obj = Config(**FAKE_CONFIG_DICT)
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    sentinel_obj = object()
    create_engine_mock_obj = mock.Mock(return_value=sentinel_obj)
    monkeypatch.setattr(db_database, "create_engine", create_engine_mock_obj)
    assert db_database.get_engine() is sentinel_obj
    (url,), _ = create_engine_mock_obj.call_args
    assert url.startswith(POSTGRES_URL_PREFIX)


def test_get_engine_real_create_engine_no_connect(reset_engine_state, monkeypatch):
    """Real create_engine (lazy, no connection) on the configured URL."""
    config_obj = Config(**FAKE_CONFIG_DICT)
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    engine_obj = db_database.get_engine()
    try:
        assert engine_obj.dialect.driver == "psycopg2"
        assert "psycopg" not in sys.modules
    finally:
        engine_obj.dispose()


def test_set_engine_bypasses_config_check(reset_engine_state, monkeypatch):
    import sqlalchemy

    get_config_mock_obj = mock.Mock(return_value=Config())
    monkeypatch.setattr(db_database, "get_config", get_config_mock_obj)
    engine_obj = sqlalchemy.create_engine("sqlite://")
    db_database.set_engine(engine_obj)
    assert db_database.get_engine() is engine_obj
    get_config_mock_obj.assert_not_called()
    engine_obj.dispose()


def test_get_db_unconfigured_uses_local_sqlite(
    reset_engine_state, monkeypatch, tmp_path
):
    from sqlalchemy import text

    from market_valuation.db import main as db_main

    monkeypatch.setattr(db_database, "get_config", lambda: Config())
    with db_main.get_db() as db_session:
        assert db_session.execute(text("select 1")).scalar() == 1
        assert db_session.get_bind().url.database == str(
            tmp_path / db_database.LOCAL_DB_FILENAME
        )


def test_config_module_import_has_no_config_instance():
    assert not any(isinstance(v, Config) for v in vars(config_module).values())
