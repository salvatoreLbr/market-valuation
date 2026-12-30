"""Importing computation and service modules has no side effects.

Each module is imported in a clean interpreter, with ``sqlalchemy.create_engine``
recorded and sockets blocked, then the interpreter state is inspected.
"""

import json
import subprocess
import sys
import textwrap

import pytest

MODULE_LIST = [
    "market_valuation.cmd_cli",
    "market_valuation.single_name.backtesting_strategy",
    "market_valuation.single_name.analysis_functions",
    "market_valuation.chart",
    "market_valuation.batch_backtest",
    "market_valuation.auth.authorization",
    "market_valuation.progress",
    "market_valuation.db.main",
    "market_valuation.db.gateway",
    "market_valuation.single_name.elliot_waves",
    "market_valuation.single_name.utils",
    "market_valuation.config",
    "market_valuation.db.database",
]

_PROBE_SCRIPT = textwrap.dedent(
    """
    import importlib, json, socket, sys
    import sqlalchemy

    create_engine_call_list = []
    real_create_engine = sqlalchemy.create_engine

    def spy_create_engine(*args, **kwargs):
        create_engine_call_list.append(repr(args))
        return real_create_engine("sqlite://")

    sqlalchemy.create_engine = spy_create_engine
    import sqlalchemy.engine
    sqlalchemy.engine.create_engine = spy_create_engine

    connect_list = []

    def blocked(*args, **kwargs):
        connect_list.append(repr(args))
        raise OSError("network blocked")

    socket.socket.connect = blocked
    socket.create_connection = blocked

    importlib.import_module(sys.argv[1])

    from market_valuation import config
    from market_valuation.db import database

    print(json.dumps({
        "streamlit": sorted(m for m in sys.modules if m.split(".")[0] == "streamlit"),
        "create_engine": create_engine_call_list,
        "connect": connect_list,
        "engine_none": database._engine_obj is None,
        "session_factory_none": database._session_factory_obj is None,
        "config_calls": config.get_config.cache_info().misses
            + config.get_config.cache_info().hits,
    }))
    """
)


@pytest.mark.parametrize("module_name", MODULE_LIST)
def test_import_has_no_side_effects(module_name, tmp_path):
    #: cwd outside the project: no .streamlit/secrets.toml can be found there
    completed_obj = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, module_name],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        timeout=120,
    )
    assert completed_obj.returncode == 0, completed_obj.stderr
    result_dict = json.loads(completed_obj.stdout.strip().splitlines()[-1])
    assert result_dict["streamlit"] == [], "streamlit imported"
    assert result_dict["create_engine"] == [], "engine created at import"
    assert result_dict["connect"] == [], "network/DB connection at import"
    assert result_dict["engine_none"] and result_dict["session_factory_none"]
    assert result_dict["config_calls"] == 0, "secrets read at import"
