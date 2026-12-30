import importlib
import sys
from pathlib import Path

import streamlit as st

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "market_valuation"


def test_init_session_dataframe(monkeypatch):
    """With an empty DB the session dataframes are created without errors."""
    #: Streamlit runs from src/market_valuation: ``pages`` is a top-level package
    monkeypatch.syspath_prepend(str(APP_PATH))
    session_dict = {}
    monkeypatch.setattr(st, "session_state", session_dict)
    #: Leave no ``pages`` modules behind for the other tests
    for name in [n for n in sys.modules if n.split(".")[0] == "pages"]:
        monkeypatch.delitem(sys.modules, name)
    pages_utils = importlib.import_module("pages.utils")
    try:
        pages_utils.init_session_dataframes()
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "pages"]:
            del sys.modules[name]
    assert session_dict["update_front_end_df"] is False
