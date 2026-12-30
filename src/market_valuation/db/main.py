from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.orm import Session

from market_valuation.db.database import Base, get_engine, get_session_factory

__all__ = ["Base", "get_db", "init_db"]


def init_db() -> None:
    """Create the missing tables (development and tests only).

    The schema of the application DB is managed with Alembic migrations;
    this is no longer run at import time.
    """
    from market_valuation.db import models  # noqa: F401  (register the tables)

    Base.metadata.create_all(bind=get_engine())


@contextmanager
def get_db() -> Iterator[Session]:
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
