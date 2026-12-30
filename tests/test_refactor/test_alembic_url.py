"""Tests for the DB URL resolution of ``alembic/env.py`` (no URL in alembic.ini).

Alembic always runs in a subprocess, from a temporary copy of ``alembic.ini``
+ ``alembic/`` and with ``HOME`` pointed to an empty temporary directory, so
that no real secrets (``.streamlit/secrets.toml``) can be read and no real
database is touched. Only temporary SQLite files are used; the postgresql
URLs of the fallback tests are fake and never connected to (the engine
factory is replaced by a recorder).
"""

import os
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from market_valuation.db.models import Base

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENV_ERROR = "Database URL not configured"
HEAD_REVISION = "c5d8f0a3e621"

# Runner executed in the subprocess: optionally patches get_config and the
# engine factory, then calls the alembic CLI. Patches are driven by env vars.
RUNNER_SOURCE = textwrap.dedent(
    """
    import os
    import sys

    import sqlalchemy

    if os.environ.get("TEST_FAKE_CONFIG"):
        import market_valuation.config as mv_config

        def _fake_get_config():
            return mv_config.Config(
                DATABASE_USER=os.environ.get("TEST_FAKE_USER", "fakeuser"),
                DATABASE_PSW=os.environ["TEST_FAKE_PSW"],
                DATABASE_SERVER=os.environ.get(
                    "TEST_FAKE_SERVER", "fake-host.invalid:5432"
                ),
                DATABASE_NAME=os.environ.get("TEST_FAKE_NAME", "fakedb"),
            )

        mv_config.get_config = _fake_get_config
        print("EXPECTED_URL=" + _fake_get_config().DATABASE_URL)

    if os.environ.get("TEST_RECORD_ENGINE"):

        def _recording_engine_from_config(configuration, prefix="", **kw):
            print("ENGINE_URL=" + configuration[prefix + "url"])
            raise SystemExit(42)

        sqlalchemy.engine_from_config = _recording_engine_from_config

    from alembic.config import main

    main(argv=sys.argv[1:], prog="alembic")
    """
)


@pytest.fixture
def alembic_dir(tmp_path: Path) -> Path:
    """Temporary cwd with copies of alembic.ini and alembic/ (no .streamlit)."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    shutil.copy(PROJECT_DIR / "alembic.ini", work_dir / "alembic.ini")
    shutil.copytree(
        PROJECT_DIR / "alembic",
        work_dir / "alembic",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (work_dir / "runner.py").write_text(RUNNER_SOURCE)
    return work_dir


def _run_alembic(
    work_dir: Path, arg_list: list[str], extra_env_dict: dict | None = None
) -> subprocess.CompletedProcess:
    home_dir = work_dir.parent / "home"
    home_dir.mkdir(exist_ok=True)
    env_dict = {
        k: v
        for k, v in os.environ.items()
        if k != "MV_DATABASE_URL" and not k.startswith("TEST_")
    }
    env_dict["HOME"] = str(home_dir)
    env_dict.update(extra_env_dict or {})
    return subprocess.run(
        [sys.executable, "runner.py", *arg_list],
        cwd=work_dir,
        env=env_dict,
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )


def _tables(db_path: Path) -> set:
    with sqlite3.connect(db_path) as conn_obj:
        row_list = conn_obj.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    return {r[0] for r in row_list}


# 1. alembic.ini --------------------------------------------------------------


def test_alembic_ini_has_no_url_or_credentials():
    text = (PROJECT_DIR / "alembic.ini").read_text()
    assert "postgresql://" not in text
    assert "postgres://" not in text
    assert not re.search(r"^\s*sqlalchemy\.url\s*=", text, flags=re.MULTILINE)
    assert "aivencloud" not in text


# 2. MV_DATABASE_URL + SQLite ---------------------------------------------------


def test_upgrade_head_on_empty_sqlite_is_not_applicable(alembic_dir: Path):
    """The chain has no table-creating revision: the baseline only adds
    ``idRunEv`` to pre-existing tables. On an empty DB it must fail with
    'no such table' -- which also proves the env URL reached the engine."""
    db_path = alembic_dir.parent / "empty.db"
    result_obj = _run_alembic(
        alembic_dir,
        ["upgrade", "head"],
        {"MV_DATABASE_URL": f"sqlite:///{db_path}"},
    )
    assert result_obj.returncode != 0
    assert "no such table" in result_obj.stderr
    assert ENV_ERROR not in result_obj.stderr
    assert db_path.exists()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Migration chain is PostgreSQL-only: e75c8f4c83f1 uses op.alter_column "
        "(ALTER COLUMN ... TYPE) without batch mode, which SQLite does not "
        "support; env.py's online mode does not set render_as_batch. "
        "Not related to the URL change."
    ),
)
def test_upgrade_head_on_sqlite_with_pre_baseline_schema(alembic_dir: Path):
    """Pre-baseline schema = models without the columns added by the chain."""
    db_path = alembic_dir.parent / "prebaseline.db"
    import sqlalchemy

    engine_obj = sqlalchemy.create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine_obj)
    with engine_obj.begin() as conn_obj:
        for table in ("StocksAnalytics", "StocksSimulationEV"):
            conn_obj.exec_driver_sql(f'ALTER TABLE "{table}" DROP COLUMN "idRunEv"')
        conn_obj.exec_driver_sql('ALTER TABLE "DataSimulationEV" DROP COLUMN "idRunEv"')
        conn_obj.exec_driver_sql(
            'ALTER TABLE "DataSimulationEV" ADD COLUMN "idRunEv" INTEGER'
        )
    engine_obj.dispose()

    result_obj = _run_alembic(
        alembic_dir,
        ["upgrade", "head"],
        {"MV_DATABASE_URL": f"sqlite:///{db_path}"},
    )
    assert result_obj.returncode == 0, result_obj.stderr


def test_stamp_and_current_report_head_on_sqlite(alembic_dir: Path):
    """Tables from db/models.py on a temp SQLite file, then stamp + current."""
    db_path = alembic_dir.parent / "models.db"
    import sqlalchemy

    engine_obj = sqlalchemy.create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine_obj)
    engine_obj.dispose()
    env_dict = {"MV_DATABASE_URL": f"sqlite:///{db_path}"}

    stamp_obj = _run_alembic(alembic_dir, ["stamp", "head"], env_dict)
    assert stamp_obj.returncode == 0, stamp_obj.stderr
    current_obj = _run_alembic(alembic_dir, ["current"], env_dict)
    assert current_obj.returncode == 0, current_obj.stderr
    assert f"{HEAD_REVISION} (head)" in current_obj.stdout
    assert set(Base.metadata.tables) <= _tables(db_path)


# 3. no URL anywhere -----------------------------------------------------------


def test_no_url_and_no_secrets_raises_runtime_error(alembic_dir: Path):
    result_obj = _run_alembic(alembic_dir, ["current"])
    assert result_obj.returncode != 0
    assert "RuntimeError" in result_obj.stderr
    assert ENV_ERROR in result_obj.stderr
    assert "MV_DATABASE_URL" in result_obj.stderr


def test_empty_env_var_falls_through_to_runtime_error(alembic_dir: Path):
    result_obj = _run_alembic(alembic_dir, ["current"], {"MV_DATABASE_URL": ""})
    assert result_obj.returncode != 0
    assert ENV_ERROR in result_obj.stderr


# 4. fallback to the app config -------------------------------------------------


def _lines(stdout: str, prefix: str) -> list[str]:
    return [
        line[len(prefix) :] for line in stdout.splitlines() if line.startswith(prefix)
    ]


def test_fallback_uses_config_database_url(alembic_dir: Path):
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {"TEST_FAKE_CONFIG": "1", "TEST_RECORD_ENGINE": "1", "TEST_FAKE_PSW": "pw"},
    )
    assert result_obj.returncode == 42, result_obj.stderr
    expected_list = _lines(result_obj.stdout, "EXPECTED_URL=")
    engine_list = _lines(result_obj.stdout, "ENGINE_URL=")
    assert expected_list == [
        "postgresql+psycopg2://fakeuser:pw@fake-host.invalid:5432/fakedb"
    ]
    assert engine_list == expected_list


@pytest.mark.parametrize(
    "partial_dict",
    [
        {"TEST_FAKE_USER": ""},
        {"TEST_FAKE_NAME": ""},
        {"TEST_FAKE_USER": "", "TEST_FAKE_NAME": ""},
        {"TEST_FAKE_SERVER": ""},
    ],
    ids=["no-user", "no-name", "no-user-no-name", "no-server"],
)
def test_partial_config_raises_runtime_error(alembic_dir: Path, partial_dict: dict):
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {
            "TEST_FAKE_CONFIG": "1",
            "TEST_RECORD_ENGINE": "1",
            "TEST_FAKE_PSW": "pw",
            **partial_dict,
        },
    )
    assert result_obj.returncode not in (0, 42), result_obj.stdout
    assert _lines(result_obj.stdout, "ENGINE_URL=") == []
    assert "RuntimeError" in result_obj.stderr
    assert ENV_ERROR in result_obj.stderr


def test_env_var_has_priority_over_config(alembic_dir: Path, tmp_path: Path):
    url = f"sqlite:///{tmp_path / 'prio.db'}"
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {
            "TEST_FAKE_CONFIG": "1",
            "TEST_RECORD_ENGINE": "1",
            "TEST_FAKE_PSW": "pw",
            "MV_DATABASE_URL": url,
        },
    )
    assert result_obj.returncode == 42, result_obj.stderr
    assert _lines(result_obj.stdout, "ENGINE_URL=") == [url]


# 5. '%' in the URL -------------------------------------------------------------


@pytest.mark.parametrize("password", ["p%40ss", "100%25", "a%%b"])
def test_percent_in_config_url_reaches_engine_unchanged(
    alembic_dir: Path, password: str
):
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {
            "TEST_FAKE_CONFIG": "1",
            "TEST_RECORD_ENGINE": "1",
            "TEST_FAKE_PSW": password,
        },
    )
    assert result_obj.returncode == 42, result_obj.stderr
    engine_list = _lines(result_obj.stdout, "ENGINE_URL=")
    assert engine_list == [
        f"postgresql+psycopg2://fakeuser:{password}@fake-host.invalid:5432/fakedb"
    ]


def test_percent_in_env_url_reaches_engine_unchanged(alembic_dir: Path, tmp_path):
    url = f"sqlite:///{tmp_path / 'a%40b.db'}"
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {"TEST_RECORD_ENGINE": "1", "MV_DATABASE_URL": url},
    )
    assert result_obj.returncode == 42, result_obj.stderr
    assert _lines(result_obj.stdout, "ENGINE_URL=") == [url]


def test_percent_in_sqlite_url_end_to_end(alembic_dir: Path, tmp_path: Path):
    """Real engine: '%40' in the path is decoded by SQLAlchemy to '@'."""
    url = f"sqlite:///{tmp_path / 'x%40y.db'}"
    result_obj = _run_alembic(alembic_dir, ["stamp", "head"], {"MV_DATABASE_URL": url})
    assert result_obj.returncode == 0, result_obj.stderr
    assert (tmp_path / "x@y.db").exists()
    assert not (tmp_path / "x%40y.db").exists()
    assert not (tmp_path / "x%%40y.db").exists()


# 6. lint ----------------------------------------------------------------------


def test_ruff_check_env_py():
    result_obj = subprocess.run(
        ["uv", "run", "ruff", "check", "alembic/env.py"],
        cwd=PROJECT_DIR,
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )
    assert result_obj.returncode == 0, result_obj.stdout + result_obj.stderr


# 7. psycopg2 driver for postgresql URLs ---------------------------------------


@pytest.mark.parametrize(
    ("env_url", "expected_url"),
    [
        (
            "postgresql://fakeuser:pw@fake-host.invalid:5432/fakedb",
            "postgresql+psycopg2://fakeuser:pw@fake-host.invalid:5432/fakedb",
        ),
        (
            "postgres://fakeuser:pw@fake-host.invalid/fakedb",
            "postgresql+psycopg2://fakeuser:pw@fake-host.invalid/fakedb",
        ),
        (
            "postgresql+psycopg2://fakeuser:pw@fake-host.invalid/fakedb",
            "postgresql+psycopg2://fakeuser:pw@fake-host.invalid/fakedb",
        ),
        (
            "postgresql://fakeuser:p%40ss@fake-host.invalid/fakedb",
            "postgresql+psycopg2://fakeuser:p%40ss@fake-host.invalid/fakedb",
        ),
    ],
    ids=["postgresql", "postgres", "explicit-psycopg2", "percent"],
)
def test_env_postgres_url_gets_psycopg2_driver(
    alembic_dir: Path, env_url: str, expected_url: str
):
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {"TEST_RECORD_ENGINE": "1", "MV_DATABASE_URL": env_url},
    )
    assert result_obj.returncode == 42, result_obj.stderr
    assert _lines(result_obj.stdout, "ENGINE_URL=") == [expected_url]


def test_env_postgres_url_offline_sql_without_db(alembic_dir: Path):
    """Offline mode (--sql): the dialect is resolved from the URL, no DB and
    no psycopg (v3) needed; the output is PostgreSQL DDL."""
    result_obj = _run_alembic(
        alembic_dir,
        ["upgrade", "head", "--sql"],
        {"MV_DATABASE_URL": "postgresql://fakeuser:pw@fake-host.invalid/fakedb"},
    )
    assert result_obj.returncode == 0, result_obj.stderr
    assert "No module named 'psycopg'" not in result_obj.stderr
    assert "alembic_version" in result_obj.stdout
    assert HEAD_REVISION in result_obj.stdout
    assert "pw@" not in result_obj.stdout


def test_env_postgres_url_online_does_not_import_psycopg3(alembic_dir: Path):
    """Online mode with the real engine_from_config: the engine is built with
    psycopg2 and the connection attempt to a fake .invalid host fails with an
    OperationalError, never with ModuleNotFoundError for psycopg."""
    result_obj = _run_alembic(
        alembic_dir,
        ["current"],
        {"MV_DATABASE_URL": "postgresql://fakeuser:pw@fake-host.invalid:1/fakedb"},
    )
    assert result_obj.returncode != 0
    assert "No module named 'psycopg'" not in result_obj.stderr
    assert "psycopg2" in result_obj.stderr
    assert ENV_ERROR not in result_obj.stderr
