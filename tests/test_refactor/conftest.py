"""Shared fixtures for the refactor tests: synthetic prices, in-memory SQLite,
no network."""

import socket
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from sqlalchemy.pool import StaticPool

from market_valuation.db import database as db_database
from market_valuation.db import main as db_main


def make_prices_df(n: int = 600, seed: int = 11) -> pd.DataFrame:
    """Synthetic OHLCV prices (geometric random walk), one row per day."""
    rng_obj = np.random.default_rng(seed)
    close_array = 100 * np.exp(np.cumsum(rng_obj.normal(0.0003, 0.015, n)))
    open_array = close_array * (1 + rng_obj.normal(0, 0.003, n))
    high_array = np.maximum(open_array, close_array) * (
        1 + np.abs(rng_obj.normal(0, 0.006, n))
    )
    low_array = np.minimum(open_array, close_array) * (
        1 - np.abs(rng_obj.normal(0, 0.006, n))
    )
    volume_array = rng_obj.integers(1_000, 1_000_000, n).astype(float)
    date_list = [date(2015, 1, 1) + timedelta(days=i) for i in range(n)]
    return pd.DataFrame(
        {
            "symbol": "TEST",
            "date": date_list,
            "open": open_array,
            "high": high_array,
            "low": low_array,
            "close": close_array,
            "volume": volume_array,
            "adjclose": close_array,
        }
    )


@pytest.fixture
def prices_df() -> pd.DataFrame:
    return make_prices_df()


@pytest.fixture
def no_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("network access attempted in a unit test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def engine_obj():
    """In-memory SQLite engine installed with ``set_engine`` + ``init_db``."""
    previous_engine_obj = db_database._engine_obj
    engine_obj = sqlalchemy.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    db_database.set_engine(engine_obj)
    db_main.init_db()
    yield engine_obj
    engine_obj.dispose()
    db_database.set_engine(previous_engine_obj)
