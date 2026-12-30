"""Global DB safety net for the whole test suite.

``get_engine()`` falls back to a SQLite file ``local_market_valuation.db`` in
the current directory when no DB is configured. No test may create or change it in the
repository: every test runs with ``MV_DATABASE_URL`` pointing to a SQLite file
in a temporary folder (tables already created) and with the module globals of
``db.database`` reset before and after.

Tests that exercise the fallback itself remove ``MV_DATABASE_URL`` and
``chdir`` to their own ``tmp_path``. Fixtures that call ``set_engine`` (e.g.
``tests/test_db/conftest.py``) still win: ``set_engine`` bypasses the URL.
"""

import shutil
from pathlib import Path

import pytest
import sqlalchemy

from market_valuation.db import database as db_database

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def _template_db_path(tmp_path_factory) -> Path:
    """SQLite file with all the model tables, copied for each test."""
    from market_valuation.db import models  # noqa: F401  (register the tables)

    db_path = tmp_path_factory.mktemp("template_db") / "template.db"
    engine_obj = sqlalchemy.create_engine(f"sqlite:///{db_path}")
    db_database.Base.metadata.create_all(bind=engine_obj)
    engine_obj.dispose()
    return db_path


@pytest.fixture(autouse=True)
def _isolated_db(_template_db_path, tmp_path_factory, monkeypatch):
    """Every test sees a fresh temporary SQLite DB via ``MV_DATABASE_URL``.

    A user's ``local_market_valuation.db`` in the repository root is
    legitimate (the CLI creates it): the test fails only if it creates or
    changes that file (mtime or size).
    """
    leaked_path = REPO_ROOT / db_database.LOCAL_DB_FILENAME
    before_tuple = _file_signature(leaked_path)
    db_path = tmp_path_factory.mktemp("test_db") / "test_market_valuation.db"
    shutil.copyfile(_template_db_path, db_path)
    monkeypatch.setenv(db_database.DATABASE_URL_ENV, f"sqlite:///{db_path}")
    saved_tuple = (db_database._engine_obj, db_database._session_factory_obj)
    db_database._engine_obj = None
    db_database._session_factory_obj = None
    yield db_path
    engine_obj = db_database._engine_obj
    #: tests may install sentinels or mocks: dispose real engines only
    if isinstance(engine_obj, sqlalchemy.Engine) and engine_obj is not saved_tuple[0]:
        engine_obj.dispose()
    db_database._engine_obj, db_database._session_factory_obj = saved_tuple
    after_tuple = _file_signature(leaked_path)
    if before_tuple is None:
        assert after_tuple is None, f"test created {leaked_path}"
    else:
        assert after_tuple == before_tuple, f"test changed {leaked_path}"


def _file_signature(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` of a file, ``None`` if it does not exist."""
    try:
        stat_obj = path.stat()
    except FileNotFoundError:
        return None
    return stat_obj.st_mtime_ns, stat_obj.st_size
