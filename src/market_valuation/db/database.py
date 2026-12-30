import os
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from market_valuation.config import get_config, with_psycopg2_driver

Base = declarative_base()

#: Environment variable with an explicit DB URL (overrides the secrets)
DATABASE_URL_ENV = "MV_DATABASE_URL"
#: SQLite file created in the working folder when no DB is configured
LOCAL_DB_FILENAME = "local_market_valuation.db"

#: Created on first use (no connection or secrets read at import time)
_engine_obj: Engine | None = None
_session_factory_obj: sessionmaker | None = None


def local_db_path() -> Path:
    """Path of the local SQLite DB (in the folder the command is run from)."""
    return Path.cwd() / LOCAL_DB_FILENAME


def _create_local_engine() -> Engine:
    """SQLite engine on ``local_db_path()``, with the missing tables created.

    Used when neither ``MV_DATABASE_URL`` nor the [db] secrets are set. The
    schema comes from the models (``create_all``): the Alembic migrations are
    PostgreSQL only.
    """
    db_path = local_db_path()
    print(f"Database non configurato: uso il database locale {db_path}")
    engine_obj = create_engine(
        f"sqlite:///{db_path}",
        #: Streamlit runs the pages in different threads
        connect_args={"check_same_thread": False},
    )
    from market_valuation.db import models  # noqa: F401  (register the tables)

    Base.metadata.create_all(bind=engine_obj)
    return engine_obj


def get_engine() -> Engine:
    """Engine of the application DB, created lazily on first use.

    Source, in order: ``MV_DATABASE_URL``, the [db] secrets (PostgreSQL),
    otherwise a local SQLite file (see ``_create_local_engine``).
    """
    global _engine_obj
    if _engine_obj is None:
        url = with_psycopg2_driver(os.environ.get(DATABASE_URL_ENV, ""))
        config_obj = get_config()
        if url:
            _engine_obj = create_engine(url, pool_pre_ping=True)
        elif config_obj.is_db_configured:
            _engine_obj = create_engine(config_obj.DATABASE_URL, pool_pre_ping=True)
        else:
            _engine_obj = _create_local_engine()
    return _engine_obj


def get_session_factory() -> sessionmaker:
    global _session_factory_obj
    if _session_factory_obj is None:
        _session_factory_obj = sessionmaker(
            autocommit=False, autoflush=False, bind=get_engine()
        )
    return _session_factory_obj


def set_engine(engine_obj: Engine) -> None:
    """Use another engine (tests, scripts): sessions are bound to it."""
    global _engine_obj, _session_factory_obj
    _engine_obj = engine_obj
    _session_factory_obj = None
