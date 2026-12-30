"""Config (lazy, cached, no credentials in repr) and lazy DB setup."""

import dataclasses
import sys
import types
from unittest import mock

import pandas as pd
import pytest

from market_valuation import config as config_module
from market_valuation.config import Config, get_config
from market_valuation.db import database as db_database
from market_valuation.db import main as db_main
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_table

SECRETS_DICT = {
    "db": {
        "DATABASE_NAME": "mv_db",
        "DATABASE_USER": "mv_user",
        "DATABASE_PSW": "s3cr3t-psw",
        "DATABASE_SERVER": "db.example:5432",
        "SQLALCHEMY_DATABASE_NAME": "aiven_db",
        "SQLALCHEMY_DATABASE_USER": "aiven_user",
        "SQLALCHEMY_DATABASE_PSW": "aiven-psw-xyz",
        "UNKNOWN_DB_KEY": "ignored",
    },
    "login": {
        "SECRET_KEY": "super-secret-key",
        "ALGORITHM": "HS256",
        "ROUNDS": 5,
        "PSW_ADMIN": "admin-psw-123",
        "EMAIL_ADMIN": "admin@x.it",
        "UNKNOWN_LOGIN_KEY": 1,
    },
}


class _FakeSecrets:
    """Stand-in for ``st.secrets`` that counts the reads."""

    def __init__(self, secrets_dict: dict, error: Exception | None = None):
        self.secrets_dict = secrets_dict
        self.error = error
        self.get_count = 0

    def get(self, key, default=None):
        self.get_count += 1
        if self.error is not None:
            raise self.error
        return self.secrets_dict.get(key, default)


@pytest.fixture
def fake_streamlit(monkeypatch):
    """Install a fake ``streamlit`` module and clear the config cache."""

    def _install(secrets_obj):
        fake_module_obj = types.ModuleType("streamlit")
        fake_module_obj.secrets = secrets_obj
        monkeypatch.setitem(sys.modules, "streamlit", fake_module_obj)
        get_config.cache_clear()
        return secrets_obj

    yield _install
    get_config.cache_clear()


#########################
#### Config #############
#########################
def test_get_config_reads_secrets_once(fake_streamlit):
    secrets_obj = fake_streamlit(_FakeSecrets(SECRETS_DICT))
    first_config_obj = get_config()
    get_count = secrets_obj.get_count
    assert get_count == 2  # "db" and "login"
    second_config_obj = get_config()
    assert second_config_obj is first_config_obj
    assert secrets_obj.get_count == get_count
    assert first_config_obj.DATABASE_USER == "mv_user"
    assert first_config_obj.ROUNDS == 5


def test_get_config_fallback_when_secrets_missing(fake_streamlit, capsys):
    fake_streamlit(_FakeSecrets({}, error=FileNotFoundError("no secrets.toml")))
    config_obj = get_config()
    assert config_obj == Config()
    assert config_obj.DATABASE_USER == "" and config_obj.ROUNDS == ""
    #: message names the error type only
    out = capsys.readouterr().out
    assert "FileNotFoundError" in out and "no secrets.toml" not in out


def test_get_config_fallback_when_streamlit_import_fails(monkeypatch):
    get_config.cache_clear()
    monkeypatch.setitem(sys.modules, "streamlit", None)  # import -> ImportError
    try:
        assert get_config() == Config()
    finally:
        get_config.cache_clear()


def test_from_secrets_ignores_unknown_keys():
    config_obj = Config.from_secrets(SECRETS_DICT)
    assert not hasattr(config_obj, "UNKNOWN_DB_KEY")
    assert not hasattr(config_obj, "UNKNOWN_LOGIN_KEY")
    #: a secrets.toml with the keys removed from Config still loads
    for name in ("SECRET_KEY", "ALGORITHM", "PSW_ADMIN", "SQLALCHEMY_DATABASE_PSW"):
        assert not hasattr(config_obj, name)
    assert {field_obj.name for field_obj in dataclasses.fields(Config)} == {
        "DATABASE_NAME",
        "DATABASE_USER",
        "DATABASE_PSW",
        "DATABASE_SERVER",
        "ROUNDS",
    }
    #: missing sections or None sections give defaults
    assert Config.from_secrets({}) == Config()
    assert Config.from_secrets({"db": None, "login": None}) == Config()


def test_config_is_frozen():
    config_obj = Config.from_secrets(SECRETS_DICT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config_obj.DATABASE_USER = "x"  # type: ignore[misc]


def test_url_property():
    config_obj = Config.from_secrets(SECRETS_DICT)
    assert (
        config_obj.DATABASE_URL
        == "postgresql+psycopg2://mv_user:s3cr3t-psw@db.example:5432/mv_db"
    )


def test_repr_and_str_hide_credentials():
    config_obj = Config.from_secrets(SECRETS_DICT)
    for text in (repr(config_obj), str(config_obj), f"{config_obj}"):
        for secret in (
            "s3cr3t-psw",
            "aiven-psw-xyz",
            "super-secret-key",
            "admin-psw-123",
            "mv_user",
            "admin@x.it",
        ):
            assert secret not in text


#########################
#### Lazy engine ########
#########################
@pytest.fixture
def reset_engine_state(monkeypatch, tmp_path):
    """No engine, no ``MV_DATABASE_URL``, cwd in a temporary folder (a local
    SQLite fallback, if any, lands there and not in the repository)."""
    saved_tuple = (db_database._engine_obj, db_database._session_factory_obj)
    db_database._engine_obj = None
    db_database._session_factory_obj = None
    monkeypatch.delenv(db_database.DATABASE_URL_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    yield
    db_database._engine_obj, db_database._session_factory_obj = saved_tuple


def test_get_engine_is_lazy_and_cached(reset_engine_state, monkeypatch):
    config_obj = Config.from_secrets(SECRETS_DICT)
    monkeypatch.setattr(db_database, "get_config", lambda: config_obj)
    sentinel_engine_obj = object()
    create_engine_mock_obj = mock.Mock(return_value=sentinel_engine_obj)
    monkeypatch.setattr(db_database, "create_engine", create_engine_mock_obj)

    assert create_engine_mock_obj.call_count == 0
    assert db_database.get_engine() is sentinel_engine_obj
    assert db_database.get_engine() is sentinel_engine_obj
    create_engine_mock_obj.assert_called_once_with(
        config_obj.DATABASE_URL, pool_pre_ping=True
    )


def test_set_engine_resets_session_factory(reset_engine_state):
    import sqlalchemy

    first_engine_obj = sqlalchemy.create_engine("sqlite://")
    second_engine_obj = sqlalchemy.create_engine("sqlite://")
    db_database.set_engine(first_engine_obj)
    first_factory_obj = db_database.get_session_factory()
    assert db_database.get_session_factory() is first_factory_obj
    assert first_factory_obj.kw["bind"] is first_engine_obj
    db_database.set_engine(second_engine_obj)
    assert db_database.get_engine() is second_engine_obj
    second_factory_obj = db_database.get_session_factory()
    assert second_factory_obj is not first_factory_obj
    assert second_factory_obj.kw["bind"] is second_engine_obj


def test_set_engine_init_db_get_db_end_to_end(engine_obj):
    import sqlalchemy

    table_set = set(sqlalchemy.inspect(engine_obj).get_table_names())
    assert {"Users", "Trades", "StocksSimulationRSIMFI"} <= table_set
    with db_main.get_db() as db_session:
        assert db_session.get_bind() is engine_obj
        created, _ = create_table(
            db_session,
            models.Users,
            [{"name": "A", "email": "a@x.it", "password": "p", "role": "user"}],
        )
        assert created
    #: a new session sees the committed row
    with db_main.get_db() as db_session:
        users_df = get_table(db_session, models.Users)
    assert isinstance(users_df, pd.DataFrame)
    assert list(users_df.email) == ["a@x.it"]


def test_get_db_closes_session(engine_obj):
    with db_main.get_db() as db_session:
        close_spy_obj = mock.patch.object(
            db_session, "close", wraps=db_session.close
        ).start()
    close_spy_obj.assert_called_once()
    mock.patch.stopall()


def test_config_module_has_no_import_time_secrets():
    #: there is no module-level Config instance holding values
    module_value_list = [
        value for value in vars(config_module).values() if isinstance(value, Config)
    ]
    assert module_value_list == []


def test_get_engine_unconfigured_falls_back_to_local_sqlite(
    reset_engine_state, monkeypatch, tmp_path
):
    """Empty secrets and no env URL: SQLite in cwd, no RuntimeError."""
    import sqlalchemy

    monkeypatch.setattr(db_database, "get_config", lambda: Config())
    engine_obj = db_database.get_engine()
    db_path = tmp_path / db_database.LOCAL_DB_FILENAME
    assert engine_obj.url.database == str(db_path)
    assert db_path.exists()
    assert "Users" in sqlalchemy.inspect(engine_obj).get_table_names()
