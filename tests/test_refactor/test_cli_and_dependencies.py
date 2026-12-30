"""Tests for the CLI refactor (cli.py), the dependency clean-up in
pyproject.toml and ``instrument_refactored.py`` not being imported.

No network and no real DB: ``Company`` / ``YahooQueryAdapter`` are replaced
by fakes that return synthetic prices; every CLI run happens in a tmp cwd.
"""

import ast
import importlib
import importlib.metadata as importlib_metadata
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from click.testing import CliRunner

from market_valuation import cli as cli_module
from market_valuation.single_name.analysis_functions import (
    TechnicalAnalysis,
)
from market_valuation.single_name.utils import (
    compute_trades_and_performance,
)
from tests.test_refactor.conftest import make_prices_df

ROOT_PATH = Path(__file__).resolve().parents[2]
SCAN_DIR_LIST = ["src", "alembic", "tests"]
REMOVED_DIST_LIST = [
    "WTForms",
    "python-dateutil",
    "sqlalchemy-migrate",
    "seaborn",
    "fastapi",
    "sqlparse",
    "tornado",
    "gitpython",
    "cryptography",
    "passlib",
]
#: import names of the removed distributions
REMOVED_IMPORT_SET = {
    "wtforms",
    "dateutil",
    "migrate",
    "seaborn",
    "fastapi",
    "sqlparse",
    "tornado",
    "git",
    "cryptography",
    "passlib",
}
#: Local top-level packages (``pages`` is imported by streamlit pages as a
#: top-level package because streamlit runs from src/market_valuation)
LOCAL_IMPORT_SET = {"market_valuation", "pages", "tests", "src", "alembic_env"}
DEV_DIST_SET = {"pytest", "ruff"}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_dist_set() -> set[str]:
    pyproject_dict = tomllib.loads((ROOT_PATH / "pyproject.toml").read_text())
    requirement_list = list(pyproject_dict["project"]["dependencies"])
    for group_list in pyproject_dict.get("dependency-groups", {}).values():
        requirement_list += group_list
    return {
        _normalize(re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0])
        for requirement in requirement_list
    }


def _top_level_import_set() -> set[str]:
    """Absolute top-level module names imported anywhere in the scanned dirs."""
    module_set = set()
    for dir_name in SCAN_DIR_LIST:
        for file_path in (ROOT_PATH / dir_name).rglob("*.py"):
            if ".venv" in file_path.parts:
                continue
            tree_obj = ast.parse(file_path.read_text(), filename=str(file_path))
            for node_obj in ast.walk(tree_obj):
                if isinstance(node_obj, ast.Import):
                    for alias_obj in node_obj.names:
                        module_set.add(alias_obj.name.split(".")[0])
                elif isinstance(node_obj, ast.ImportFrom) and node_obj.level == 0:
                    module_set.add(node_obj.module.split(".")[0])
    return module_set


def _third_party_import_set() -> set[str]:
    stdlib_set = set(sys.stdlib_module_names)
    return {
        module
        for module in _top_level_import_set()
        if module not in stdlib_set and module not in LOCAL_IMPORT_SET
    }


class FakeAdapter:
    """Stands in for YahooQueryAdapter (never touches the network)."""

    def __init__(self, *args, **kwargs):
        pass


def _install_fakes(monkeypatch, prices_df: pd.DataFrame) -> dict:
    """Replace Company / YahooQueryAdapter in cli.py; return a call log."""
    call_dict = {"n_calls": 0}

    class FakeCompany:
        def __init__(self, gateway=None, ticker=None, **kwargs):
            assert isinstance(gateway, FakeAdapter)
            self.ticker = ticker

        def get_historical_prices(self, ticker=None, period=None, interval=None):
            call_dict["n_calls"] += 1
            call_dict["args_tuple"] = (ticker, period, interval)
            return prices_df.copy()

    monkeypatch.setattr(cli_module, "Company", FakeCompany)
    monkeypatch.setattr(cli_module, "YahooQueryAdapter", FakeAdapter)
    return call_dict


def _parse_field(output: str, label: str) -> str:
    match_obj = re.search(rf"^#- {re.escape(label)}: (.*)$", output, re.MULTILINE)
    assert match_obj is not None, f"missing '{label}' in output:\n{output}"
    return match_obj.group(1).strip()


def _chart_path_list(cwd_path: Path) -> list[Path]:
    return sorted((cwd_path / "output").glob("*.png"))


def _assert_chart_name(chart_path: Path, prefix: str, ticker: str, t0, t1) -> None:
    match_obj = re.fullmatch(
        rf"{re.escape(prefix)}_chart_{re.escape(ticker)}_(\d{{14}})\.png",
        chart_path.name,
    )
    assert match_obj is not None, chart_path.name
    stamp_obj = datetime.strptime(match_obj.group(1), "%Y%m%d%H%M%S")
    assert t0.replace(microsecond=0) <= stamp_obj <= t1, (stamp_obj, t0, t1)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def runner_obj() -> CliRunner:
    return CliRunner()


@pytest.fixture
def cli_prices_df() -> pd.DataFrame:
    return make_prices_df(n=500, seed=3)


# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------
def test_every_third_party_import_resolves():
    failed_list = []
    for module in sorted(_third_party_import_set()):
        try:
            importlib.import_module(module)
        except ImportError as exc:
            failed_list.append(f"{module}: {exc!r}")
    assert failed_list == []


def test_every_third_party_import_is_declared():
    declared_set = _declared_dist_set()
    dist_map_dict = importlib_metadata.packages_distributions()
    undeclared_list = []
    for module in sorted(_third_party_import_set()):
        dist_list = [_normalize(d) for d in dist_map_dict.get(module, [module])]
        if not declared_set.intersection(dist_list):
            undeclared_list.append(f"{module} -> {dist_list}")
    assert undeclared_list == []


def test_runtime_only_dependencies_declared():
    """Not imported but needed: psycopg2 for postgresql:// URLs, openpyxl
    for the Damodaran xlsx, mako for alembic templates."""
    declared_set = _declared_dist_set()
    for dist in ["psycopg2-binary", "openpyxl", "mako"]:
        assert dist in declared_set
    importlib.import_module("psycopg2")


def test_newly_added_pins():
    declared_set = _declared_dist_set()
    for dist, version in [
        ("click", "8.5.1"),
        ("pydantic", "2.14.4"),
        ("numpy", "2.5.5"),
    ]:
        assert dist in declared_set
        assert importlib_metadata.version(dist) == version


def test_removed_packages_not_declared():
    declared_set = _declared_dist_set()
    for dist in REMOVED_DIST_LIST:
        assert _normalize(dist) not in declared_set


def test_removed_packages_not_imported():
    assert _top_level_import_set() & REMOVED_IMPORT_SET == set()


@pytest.mark.parametrize(
    "dist",
    ["WTForms", "sqlalchemy-migrate", "seaborn", "fastapi", "passlib", "GitPython"],
)
def test_removed_packages_not_installed(dist):
    with pytest.raises(importlib_metadata.PackageNotFoundError):
        importlib_metadata.version(dist)


# --------------------------------------------------------------------------
# Deleted module
# --------------------------------------------------------------------------
def test_instrument_refactored_is_kept_but_not_imported():
    """Restored on purpose by the user: the file exists, but no application
    module imports it."""
    module_path = (
        ROOT_PATH / "src/market_valuation/portfolio_management/instrument_refactored.py"
    )
    assert module_path.exists()
    hit_list = []
    for file_path in (ROOT_PATH / "src").rglob("*.py"):
        if file_path.resolve() == module_path.resolve():
            continue
        tree_obj = ast.parse(file_path.read_text())
        for node_obj in ast.walk(tree_obj):
            if isinstance(node_obj, ast.Import):
                name_list = [alias.name for alias in node_obj.names]
            elif isinstance(node_obj, ast.ImportFrom):
                name_list = [node_obj.module or ""] + [
                    alias.name for alias in node_obj.names
                ]
            else:
                continue
            if any("instrument_refactored" in name for name in name_list):
                hit_list.append(str(file_path))
    assert hit_list == []


def test_no_code_references_instrument_refactored():
    hit_list = []
    for dir_name in SCAN_DIR_LIST:
        for file_path in (ROOT_PATH / dir_name).rglob("*.py"):
            if file_path.resolve() == Path(__file__).resolve():
                continue
            if "instrument_refactored" in file_path.read_text():
                hit_list.append(str(file_path))
    for file_name in ["pyproject.toml", "Makefile"]:
        file_path = ROOT_PATH / file_name
        if file_path.exists() and "instrument_refactored" in file_path.read_text():
            hit_list.append(file_name)
    assert hit_list == []


# --------------------------------------------------------------------------
# CLI: --help
# --------------------------------------------------------------------------
def test_group_help(runner_obj):
    result_obj = runner_obj.invoke(cli_module.company, ["--help"])
    assert result_obj.exit_code == 0, result_obj.output
    for command in ["rsi_mfi", "ret", "elliott_waves", "fair_value", "backtest"]:
        assert command in result_obj.output


@pytest.mark.parametrize("command", sorted(cli_module.company.commands))
def test_each_command_help(runner_obj, command):
    result_obj = runner_obj.invoke(cli_module.company, [command, "--help"])
    assert result_obj.exit_code == 0, result_obj.output
    assert "Usage:" in result_obj.output


def test_console_script_points_to_group():
    pyproject_dict = tomllib.loads((ROOT_PATH / "pyproject.toml").read_text())
    target = pyproject_dict["project"]["scripts"]["company"]
    module_name, attr = target.split(":")
    assert getattr(importlib.import_module(module_name), attr) is cli_module.company


# --------------------------------------------------------------------------
# CLI: rsi_mfi
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("indicator", "days", "buy_level", "sell_level"),
    [("rsi", 14, 35.0, 65.0), ("mfi", 10, 30.0, 70.0), ("rsi", 5, 45.0, 55.0)],
)
def test_rsi_mfi_matches_service(
    runner_obj,
    monkeypatch,
    tmp_path,
    no_network,
    cli_prices_df,
    indicator,
    days,
    buy_level,
    sell_level,
):
    monkeypatch.chdir(tmp_path)
    call_dict = _install_fakes(monkeypatch, cli_prices_df)
    t0 = datetime.now()
    result_obj = runner_obj.invoke(
        cli_module.company,
        [
            "rsi_mfi",
            "--indicator",
            indicator,
            "TEST",
            str(days),
            str(buy_level),
            str(sell_level),
        ],
    )
    t1 = datetime.now()
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    output = result_obj.output
    assert call_dict["args_tuple"] == ("TEST", "max", "1d")
    assert f"### Results for {indicator} indicator" in output

    #: Expected values from the service function on the same data
    if indicator == "rsi":
        indicator_df = TechnicalAnalysis(cli_prices_df).compute_rsi(days)
    else:
        indicator_df = TechnicalAnalysis(cli_prices_df).compute_mfi(days)
    performance_obj = compute_trades_and_performance(
        prices_analysis=cli_prices_df,
        mfi_rsi_results_df=indicator_df,
        buy_level=buy_level,
        sell_level=sell_level,
    )
    assert performance_obj.n_trade > 0  # the scenario is meaningful

    assert float(_parse_field(output, "ret_strategy")) == pytest.approx(
        performance_obj.ret_strategy, rel=1e-12
    )
    assert int(_parse_field(output, "n_trades")) == performance_obj.n_trade
    assert _parse_field(output, "last trade date") == str(
        performance_obj.last_trade_date
    )
    assert float(_parse_field(output, "indicator value today")) == round(
        performance_obj.last_value, 2
    )
    assert _parse_field(output, "suggestion today") == performance_obj.suggestion

    #: Buy & hold: first high -> last low on rows where the indicator exists
    valid_series = indicator_df.iloc[:, 0].reindex(cli_prices_df.index).notna()
    sample_df = cli_prices_df[valid_series]
    expected_bh = sample_df["low"].iloc[-1] / (sample_df["high"].iloc[0] * 1.001) - 1
    assert float(_parse_field(output, "ret_buy_hold")) == pytest.approx(
        expected_bh, rel=1e-12
    )
    #: and not on the full series (the indicator has a warm-up)
    full_bh = cli_prices_df["low"].iloc[-1] / cli_prices_df["high"].iloc[0] - 1
    assert expected_bh != pytest.approx(full_bh)

    #: Chart: ./output created, right name
    chart_list = _chart_path_list(tmp_path)
    assert len(chart_list) == 1
    _assert_chart_name(chart_list[0], indicator, "TEST", t0, t1)
    assert chart_list[0].stat().st_size > 0
    assert f"** Chart saved at {chart_list[0]}" in output


def test_rsi_mfi_reuses_existing_output_dir(
    runner_obj, monkeypatch, tmp_path, cli_prices_df
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "keep.txt").write_text("x")
    _install_fakes(monkeypatch, cli_prices_df)
    result_obj = runner_obj.invoke(
        cli_module.company, ["rsi_mfi", "TEST", "14", "30", "70"]
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert (tmp_path / "output" / "keep.txt").read_text() == "x"
    assert len(_chart_path_list(tmp_path)) == 1


def test_rsi_mfi_passes_period_interval(
    runner_obj, monkeypatch, tmp_path, cli_prices_df
):
    monkeypatch.chdir(tmp_path)
    call_dict = _install_fakes(monkeypatch, cli_prices_df)
    result_obj = runner_obj.invoke(
        cli_module.company, ["rsi_mfi", "TEST", "14", "30", "70", "5y", "1wk"]
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert call_dict["args_tuple"] == ("TEST", "5y", "1wk")


def test_rsi_mfi_no_trades(runner_obj, monkeypatch, tmp_path, cli_prices_df):
    """Levels never crossed: zero trades, empty chart trades, still a file."""
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, cli_prices_df)
    result_obj = runner_obj.invoke(
        cli_module.company, ["rsi_mfi", "TEST", "14", "0", "100"]
    )
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    assert int(_parse_field(result_obj.output, "n_trades")) == 0
    assert _parse_field(result_obj.output, "last trade date") == "None"
    assert len(_chart_path_list(tmp_path)) == 1


def test_rsi_mfi_series_shorter_than_window(runner_obj, monkeypatch, tmp_path):
    """Edge case: no indicator value at all. Records how the CLI behaves."""
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, make_prices_df(n=10, seed=1))
    result_obj = runner_obj.invoke(
        cli_module.company, ["rsi_mfi", "TEST", "14", "30", "70"]
    )
    #: Must not be an obscure crash (IndexError on an empty sample)
    assert not isinstance(result_obj.exception, IndexError), result_obj.output


# --------------------------------------------------------------------------
# CLI: ret and elliott_waves
# --------------------------------------------------------------------------
def test_ret_without_frequency_options(
    runner_obj, monkeypatch, tmp_path, cli_prices_df
):
    """--buy-frequency / --sell-frequency have no default: omitting them must
    give a click usage error, not an AttributeError from Frequency.from_string."""
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, cli_prices_df)
    result_obj = runner_obj.invoke(cli_module.company, ["ret", "TEST", "1", "1"])
    assert not isinstance(result_obj.exception, AttributeError), result_obj.output


def test_ret_runs_and_saves_chart(
    runner_obj, monkeypatch, tmp_path, no_network, cli_prices_df
):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, cli_prices_df)
    t0 = datetime.now()
    result_obj = runner_obj.invoke(
        cli_module.company,
        [
            "ret",
            "--buy-frequency",
            "SETTIMANALE",
            "--sell-frequency",
            "SETTIMANALE",
            #: "--" so that click reads the negative level as an argument
            "--",
            "TEST",
            "-1",
            "1",
        ],
    )
    t1 = datetime.now()
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    output = result_obj.output
    assert "### Results RET indicator for TEST" in output
    for label in [
        "ret_buy_hold",
        "ret_strategy",
        "n_trades",
        "last_trade_date",
        "last_trade_type",
        "last_trade_price",
    ]:
        _parse_field(output, label)
    chart_list = _chart_path_list(tmp_path)
    assert len(chart_list) == 1
    _assert_chart_name(chart_list[0], "ret", "TEST", t0, t1)


def test_elliott_waves_runs_and_saves_chart(
    runner_obj, monkeypatch, tmp_path, no_network, cli_prices_df
):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, cli_prices_df)
    t0 = datetime.now()
    result_obj = runner_obj.invoke(
        cli_module.company, ["elliott_waves", "--horizon-distr", "daily", "TEST"]
    )
    t1 = datetime.now()
    assert result_obj.exit_code == 0, (result_obj.output, result_obj.exception)
    output = result_obj.output
    assert "### Results Elliott Waves for TEST" in output
    for label in [
        "window_peak_through",
        "ret_buy_hold",
        "ret_strategy",
        "n_trades",
        "last_trade_date",
        "last_trade_type",
        "last_trade_price",
    ]:
        _parse_field(output, label)
    assert _parse_field(output, "window_peak_through") == "5"
    chart_list = _chart_path_list(tmp_path)
    assert len(chart_list) == 1
    _assert_chart_name(chart_list[0], "elliott_waves", "TEST", t0, t1)


# --------------------------------------------------------------------------
# _save_trades_chart directly
# --------------------------------------------------------------------------
def test_save_trades_chart_creates_output(monkeypatch, tmp_path, cli_prices_df):
    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / "output").exists()
    trade_list = [
        (cli_prices_df["date"].iloc[10], "buy", 101.0),
        (cli_prices_df["date"].iloc[50], "sell", 105.0),
    ]
    t0 = datetime.now()
    chart_path = cli_module._save_trades_chart(
        cli_prices_df, trade_list, prefix="rsi", ticker="ENI.MI"
    )
    t1 = datetime.now()
    assert isinstance(chart_path, Path)
    assert chart_path.parent == tmp_path / "output"
    assert chart_path.exists() and chart_path.stat().st_size > 0
    _assert_chart_name(chart_path, "rsi", "ENI.MI", t0, t1)


def test_save_trades_chart_empty_trades(monkeypatch, tmp_path, cli_prices_df):
    monkeypatch.chdir(tmp_path)
    chart_path = cli_module._save_trades_chart(
        cli_prices_df, [], prefix="ret", ticker="X"
    )
    assert chart_path.exists()


def test_cli_import_has_no_db_side_effect():
    """The old cli.py ran create_all at import; the new one must not."""
    source = (ROOT_PATH / "src/market_valuation/cli.py").read_text()
    assert "create_all" not in source
    assert "import *" not in source
