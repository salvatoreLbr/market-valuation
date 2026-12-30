"""Migrations a41c7e2d9b10 (``Watchlist.listId``, added only if missing) and
c5d8f0a3e621 (out-of-sample columns).

Alembic runs in a subprocess on a temporary SQLite file; the PostgreSQL DDL is
checked on the generated SQL, without a database.
"""

import importlib.util
import io
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy
from alembic.migration import MigrationContext
from alembic.operations import Operations

from market_valuation.db.models import Base

from .test_alembic_url import PROJECT_DIR, _run_alembic, alembic_dir  # noqa: F401

REVISION = "a41c7e2d9b10"
PREVIOUS_REVISION = "e75c8f4c83f1"


def _columns(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as conn_obj:
        row_list = conn_obj.execute('PRAGMA table_info("Watchlist")').fetchall()
    return [row_tuple[1] for row_tuple in row_list]


def _old_db(alembic_dir: Path, with_column: bool) -> tuple[Path, dict]:  # noqa: F811
    """DB at the previous revision, with one favourite already saved."""
    db_path = alembic_dir.parent / "old.db"
    env_dict = {"MV_DATABASE_URL": f"sqlite:///{db_path}"}
    engine_obj = sqlalchemy.create_engine(env_dict["MV_DATABASE_URL"])
    Base.metadata.create_all(engine_obj)
    with engine_obj.begin() as conn_obj:
        if with_column:
            conn_obj.exec_driver_sql(
                'INSERT INTO "Watchlist" ("userId", "listId", ticker) '
                "VALUES (1, 5, 'AAA')"
            )
        else:
            conn_obj.exec_driver_sql('DROP TABLE "Watchlist"')
            conn_obj.exec_driver_sql(
                'CREATE TABLE "Watchlist" (id INTEGER PRIMARY KEY, "userId" INTEGER, '
                'ticker VARCHAR(100), "shortName" VARCHAR(100))'
            )
            conn_obj.exec_driver_sql(
                """INSERT INTO "Watchlist" ("userId", ticker) VALUES (1, 'AAA')"""
            )
    engine_obj.dispose()
    result_obj = _run_alembic(alembic_dir, ["stamp", PREVIOUS_REVISION], env_dict)
    assert result_obj.returncode == 0, result_obj.stderr
    return db_path, env_dict


def test_upgrade_and_downgrade_keep_existing_column(alembic_dir: Path):  # noqa: F811
    db_path, env_dict = _old_db(alembic_dir, with_column=True)
    column_list = _columns(db_path)
    for command_list, revision in (
        (["upgrade", REVISION], REVISION),
        (["downgrade", "-1"], PREVIOUS_REVISION),
        (["upgrade", REVISION], REVISION),
    ):
        result_obj = _run_alembic(alembic_dir, command_list, env_dict)
        assert result_obj.returncode == 0, result_obj.stderr
        current_obj = _run_alembic(alembic_dir, ["current"], env_dict)
        assert revision in current_obj.stdout
        assert _columns(db_path) == column_list
        with sqlite3.connect(db_path) as conn_obj:
            row_list = conn_obj.execute(
                'SELECT "userId", "listId", ticker FROM "Watchlist"'
            ).fetchall()
        assert row_list == [(1, 5, "AAA")]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Alembic adds the foreign key with a separate ALTER, which SQLite does "
        "not support without batch mode: the chain is PostgreSQL-only (see "
        "test_alembic_url.py). The PostgreSQL DDL is checked below."
    ),
)
def test_upgrade_adds_missing_column_on_sqlite(alembic_dir: Path):  # noqa: F811
    db_path, env_dict = _old_db(alembic_dir, with_column=False)
    result_obj = _run_alembic(alembic_dir, ["upgrade", REVISION], env_dict)
    assert result_obj.returncode == 0, result_obj.stderr
    assert _columns(db_path).count("listId") == 1


def _migration(name_prefix: str):
    path = next((PROJECT_DIR / "alembic" / "versions").glob(f"{name_prefix}_*.py"))
    spec_obj = importlib.util.spec_from_file_location(f"migration_{name_prefix}", path)
    migration_obj = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(migration_obj)
    return migration_obj


def _postgresql_context(buffer_obj: io.StringIO) -> MigrationContext:
    return MigrationContext.configure(
        dialect_name="postgresql",
        opts={"as_sql": True, "output_buffer": buffer_obj},
    )


@pytest.mark.parametrize("has_column", [True, False])
def test_postgresql_ddl_online(monkeypatch, has_column):
    """Statements of ``upgrade`` with the inspected columns replaced."""
    migration_obj = _migration(REVISION)

    class _FakeInspector:
        def get_columns(self, table_name):
            assert table_name == "Watchlist"
            name_list = ["id", "ticker", *(["listId"] if has_column else [])]
            return [{"name": name} for name in name_list]

    monkeypatch.setattr(migration_obj.sa, "inspect", lambda bind: _FakeInspector())
    monkeypatch.setattr(
        migration_obj, "context", SimpleNamespace(is_offline_mode=lambda: False)
    )
    buffer_obj = io.StringIO()
    with Operations.context(_postgresql_context(buffer_obj)):
        migration_obj.upgrade()
        upgrade_sql = buffer_obj.getvalue()
        migration_obj.downgrade()
    assert buffer_obj.getvalue() == upgrade_sql, "downgrade must not emit SQL"
    if has_column:
        assert upgrade_sql == ""
    else:
        assert 'ALTER TABLE "Watchlist" ADD COLUMN "listId" INTEGER' in upgrade_sql
        assert 'REFERENCES "Lists" (id)' in upgrade_sql
        assert "NOT NULL" not in upgrade_sql


#########################
#### c5d8f0a3e621 #######
#########################
OOS_REVISION = "c5d8f0a3e621"
OOS_COLUMN_DICT = {
    "StocksSimulationRSIMFI": {
        "retStrategyOOSRSI",
        "nTradeOOSRSI",
        "retStrategyOOSMFI",
        "nTradeOOSMFI",
    },
    "StocksSimulationRetDistribution": {"retStrategyOOSRET", "nTradeOOSRET"},
    "StocksSimulationElliottWaves": {"retStrategyOOSEW", "nTradeOOSEW"},
}


def _schema_dict(db_path: Path) -> dict[str, dict[str, tuple]]:
    """table -> column -> (type, NOT NULL)."""
    with sqlite3.connect(db_path) as conn_obj:
        return {
            table: {
                row_tuple[1]: (row_tuple[2], row_tuple[3])
                for row_tuple in conn_obj.execute(f'PRAGMA table_info("{table}")')
            }
            for table in OOS_COLUMN_DICT
        }


def test_out_of_sample_columns_match_the_models(alembic_dir: Path):  # noqa: F811
    """Downgrade of the model schema, then upgrade: same columns and types."""
    db_path = alembic_dir.parent / "models.db"
    env_dict = {"MV_DATABASE_URL": f"sqlite:///{db_path}"}
    engine_obj = sqlalchemy.create_engine(env_dict["MV_DATABASE_URL"])
    Base.metadata.create_all(engine_obj)
    with engine_obj.begin() as conn_obj:
        conn_obj.exec_driver_sql(
            """INSERT INTO "StocksSimulationRSIMFI" (ticker) VALUES ('AAA')"""
        )
    engine_obj.dispose()
    model_schema_dict = _schema_dict(db_path)
    for command_list in (["stamp", "head"], ["downgrade", REVISION]):
        result_obj = _run_alembic(alembic_dir, command_list, env_dict)
        assert result_obj.returncode == 0, result_obj.stderr
    old_schema_dict = _schema_dict(db_path)
    for table, name_set in OOS_COLUMN_DICT.items():
        added_set = set(model_schema_dict[table]) - set(old_schema_dict[table])
        assert added_set == name_set | {"oosStartDate", "retBuyHoldOOS"}
        assert not any(model_schema_dict[table][name][1] for name in added_set)
    result_obj = _run_alembic(alembic_dir, ["upgrade", OOS_REVISION], env_dict)
    assert result_obj.returncode == 0, result_obj.stderr
    assert _schema_dict(db_path) == model_schema_dict
    with sqlite3.connect(db_path) as conn_obj:
        row_list = conn_obj.execute(
            'SELECT ticker, "oosStartDate" FROM "StocksSimulationRSIMFI"'
        ).fetchall()
    assert row_list == [("AAA", None)]


def test_offline_sql_of_both_migrations(alembic_dir: Path):  # noqa: F811
    env_dict = {"MV_DATABASE_URL": "postgresql://u:pw@fake-host.invalid/fakedb"}
    result_obj = _run_alembic(
        alembic_dir, ["upgrade", f"{PREVIOUS_REVISION}:head", "--sql"], env_dict
    )
    assert result_obj.returncode == 0, result_obj.stderr
    sql = result_obj.stdout
    assert 'ADD COLUMN IF NOT EXISTS "listId" INTEGER REFERENCES "Lists" (id)' in sql
    for table, name_set in OOS_COLUMN_DICT.items():
        for name in name_set | {"oosStartDate", "retBuyHoldOOS"}:
            assert f'ALTER TABLE "{table}" ADD COLUMN "{name}"' in sql
    assert f"version_num='{OOS_REVISION}'" in sql
    result_obj = _run_alembic(
        alembic_dir, ["downgrade", f"head:{PREVIOUS_REVISION}", "--sql"], env_dict
    )
    assert result_obj.returncode == 0, result_obj.stderr
    assert result_obj.stdout.count("DROP COLUMN") == 14
    assert '"listId"' not in result_obj.stdout
