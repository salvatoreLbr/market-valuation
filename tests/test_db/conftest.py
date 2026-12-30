"""Shared fixtures for the DB tests: in-memory SQLite, no network, no real DB.

``market_valuation.db`` no longer touches the DB at import time: the engine is
created lazily, so each test swaps in an in-memory SQLite engine with
``set_engine`` and creates the tables with ``init_db``.
"""

import pytest
import sqlalchemy
from sqlalchemy.pool import StaticPool

from market_valuation.db import database as db_database
from market_valuation.db import main as db_main


def _sqlite_engine():
    return sqlalchemy.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


@pytest.fixture
def engine_obj():
    """Fresh in-memory SQLite engine; every ``get_db()`` uses it."""
    previous_engine_obj = db_database._engine_obj
    engine_obj = _sqlite_engine()
    db_database.set_engine(engine_obj)
    db_main.init_db()
    yield engine_obj
    engine_obj.dispose()
    db_database.set_engine(previous_engine_obj)


@pytest.fixture
def db_session_obj(engine_obj):
    with db_main.get_db() as db_session_obj:
        yield db_session_obj
