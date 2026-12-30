"""Backup / restore against the real database (manual, not offline).

Run explicitly with ``MV_REAL_DB=1``; the offline round trip on SQLite is in
``test_gateway_and_callers.py``.
"""

import os

import pytest

from market_valuation.db.utils import create_back_up_db, create_db_from_csv

pytestmark = pytest.mark.skipif(
    os.environ.get("MV_REAL_DB") != "1",
    reason="needs the real PostgreSQL database (set MV_REAL_DB=1)",
)


def test_create_back_up_db():
    create_back_up_db()


def test_create_db_from_csv():
    create_db_from_csv(db_type="postgres")


if __name__ == "__main__":
    test_create_db_from_csv()
