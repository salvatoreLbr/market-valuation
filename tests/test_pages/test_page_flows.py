"""Pages with ``AppTest``: guests, registration, search, favourites, updates."""

import re
from datetime import datetime

import pytest
from streamlit.testing.v1 import AppTest

from market_valuation import cmd_cli
from market_valuation.db import models

from .conftest import (
    APP_PATH,
    FakeCompany,
    button_label_list,
    click,
    fill,
    insert_rows,
    page_text,
    read_table,
    seed_ev,
    seed_ew,
    seed_full,
    seed_ret,
    seed_rsi_mfi,
    seed_trades,
    seed_user,
)

UPDATE_PATTERN = re.compile("aggiorna|ricalcola|analizza ora|preferiti", re.IGNORECASE)
INDEX_BUTTON = "Aggiorna i segnali di tutti gli indici azionari"
OPEN_PAGE_LIST = ["home_page", "2_market", "0_stock", "0_equity_index", "0_sign_up"]


def _seed_lists() -> None:
    """Users 1 and 2, each with a list; AAA is a favourite of both."""
    seed_user(1, "one@x.it")
    seed_user(2, "two@x.it")
    insert_rows(
        models.Lists,
        [
            {"id": 10, "userId": 1, "listName": "Mia"},
            {"id": 11, "userId": 1, "listName": "Altra"},
            {"id": 20, "userId": 2, "listName": "Segreta"},
        ],
    )
    insert_rows(
        models.Watchlist,
        [
            {"userId": 1, "listId": 10, "ticker": "AAA", "shortName": "AAA Co"},
            {"userId": 1, "listId": 10, "ticker": "BBB", "shortName": "BBB Co"},
            {"userId": 1, "listId": 11, "ticker": "AAA", "shortName": "AAA Co"},
            {"userId": 2, "listId": 20, "ticker": "AAA", "shortName": "AAA Co"},
            {"userId": 2, "listId": 20, "ticker": "ZZZ", "shortName": "ZZZ Co"},
        ],
    )


def _favourite_set() -> set[tuple]:
    watchlist_df = read_table(models.Watchlist)
    return set(
        zip(
            watchlist_df["userId"],
            watchlist_df["listId"],
            watchlist_df["ticker"],
            strict=True,
        )
    )


FAVOURITE_SET = {
    (1, 10, "AAA"),
    (1, 10, "BBB"),
    (1, 11, "AAA"),
    (2, 20, "AAA"),
    (2, 20, "ZZZ"),
}


#########################
#### Guests #############
#########################
@pytest.mark.parametrize("page", OPEN_PAGE_LIST)
@pytest.mark.parametrize("seeded", [False, True])
def test_guest_sees_pages_without_update_buttons(open_page, page, seeded):
    if seeded:
        seed_full("AAA")
        seed_full("^GSPC", fair_value=False)
    ticker = "^GSPC" if page == "0_equity_index" else "AAA"
    app_obj = open_page(page, stock_detail=ticker)
    assert not app_obj.exception
    assert not [b for b in button_label_list(app_obj) if UPDATE_PATTERN.search(b)]
    if page in ("0_stock", "0_equity_index"):
        text = page_text(app_obj)
        assert (f"Dettagli per {ticker} Co" if seeded else "non analizzata") in text


@pytest.mark.parametrize("page", ["1_search", "3_watchlist"])
def test_guest_is_sent_to_not_logged(open_page, page):
    app_obj = open_page(page)
    assert not app_obj.exception
    assert app_obj.header[0].value == "Non sei loggato"
    assert button_label_list(app_obj) == ["Vai alla pagina di login"]


#########################
#### Registration #######
#########################
def _sign_up(app_obj, password="Secret123", repeated="Secret123", email="New@X.it "):
    fill(
        app_obj,
        {
            "Nome": "Nuovo",
            "Email": email,
            "Password": password,
            "Ripeti la password": repeated,
        },
    )
    return click(app_obj, "Crea account")


def test_sign_up_logs_in_and_opens_watchlist(open_page):
    app_obj = _sign_up(open_page("0_sign_up"))
    assert not app_obj.exception
    assert app_obj.header[0].value == "Watchlist"
    user_series = read_table(models.Users).iloc[0]
    assert (user_series["email"], user_series["role"]) == ("new@x.it", "user")
    assert app_obj.session_state["user_id"] == user_series["id"]
    assert app_obj.session_state["role"] == "user"
    assert app_obj.session_state["user_name"] == "Nuovo"


@pytest.mark.parametrize(
    ("kwargs_dict", "message"),
    [
        ({"repeated": "Other1234"}, "Le due password non coincidono"),
        ({"password": "short", "repeated": "short"}, "almeno 8 caratteri"),
        ({"email": "ONE@x.it"}, "Email già registrata"),
        ({"email": "nope"}, "indirizzo email valido"),
    ],
)
def test_sign_up_errors(open_page, kwargs_dict, message):
    seed_user(1, "one@x.it")
    app_obj = _sign_up(open_page("0_sign_up"), **kwargs_dict)
    assert not app_obj.exception
    assert message in page_text(app_obj)
    assert app_obj.session_state["user_id"] is None
    assert len(read_table(models.Users)) == 1


def test_sign_up_when_logged_in_has_no_form(open_page):
    assert button_label_list(open_page("0_sign_up", user_id=1)) == []


def test_login_with_other_case_then_logout(open_page):
    seed_user(1, "one@x.it")
    app_obj = open_page("0_login")
    fill(app_obj, {"Email": "One@X.it", "Password": "Secret123"})
    app_obj = click(app_obj, "Entra")
    assert not app_obj.exception
    assert app_obj.header[0].value == "Benvenuto User1"
    app_obj = app_obj.switch_page("pages/0_logout.py").run()
    assert not app_obj.exception
    assert app_obj.session_state["user_id"] is None


#########################
#### Market and details #
#########################
def test_market_user_updates_indices(open_page, service_obj):
    seed_full("AAA")
    seed_full("^GSPC", fair_value=False)
    app_obj = click(open_page("2_market", user_id=2), INDEX_BUTTON)
    assert not app_obj.exception
    service_obj.update_all.assert_called_once()
    kwargs_dict = service_obj.update_all.call_args.kwargs
    assert kwargs_dict["ticker"] == "^GSPC"
    assert kwargs_dict["user_id"] == 2
    assert kwargs_dict["fair_value"] is False
    service_obj.backtest_all.assert_not_called()


def test_market_opens_detail_from_lowercase_ticker(open_page):
    seed_full("AAA")
    app_obj = open_page("2_market")
    app_obj.text_input(key="ticker_select_in_market_page").input(" aaa ")
    app_obj = click(app_obj, "Dettagli azione")
    assert not app_obj.exception
    assert "Dettagli per AAA Co" in page_text(app_obj)


@pytest.mark.parametrize(
    ("button", "called", "not_called"),
    [
        ("Aggiorna segnali", "update_all", "backtest_all"),
        ("Ricalcola parametri", "backtest_all", "update_all"),
    ],
)
@pytest.mark.parametrize(
    ("page", "ticker"), [("0_stock", "AAA"), ("0_equity_index", "^GSPC")]
)
def test_user_updates_from_detail(
    open_page, service_obj, page, ticker, button, called, not_called
):
    seed_full(ticker, fair_value=ticker == "AAA")
    app_obj = click(open_page(page, user_id=2, stock_detail=ticker), button)
    assert not app_obj.exception
    getattr(service_obj, not_called).assert_not_called()
    kwargs_dict = getattr(service_obj, called).call_args.kwargs
    assert (kwargs_dict["ticker"], kwargs_dict["user_id"]) == (ticker, 2)


def test_analyse_button_for_unknown_ticker(open_page, service_obj):
    service_obj.backtest_all.side_effect = lambda ticker, user_id: (
        seed_full(ticker),
        ({"ticker": ticker}, {"a": 1}, {"a": 1}, {"a": 1}),
    )[1]
    app_obj = open_page("0_stock", user_id=1, stock_detail="AAA")
    assert "Azione non analizzata" in page_text(app_obj)
    app_obj = click(app_obj, "Analizza ora")
    assert not app_obj.exception
    #: the session tables are reloaded
    assert "Dettagli per AAA Co" in page_text(app_obj)


@pytest.mark.parametrize(
    "seed_function_list",
    [[seed_ev], [seed_rsi_mfi], [seed_ret], [seed_ew], [seed_ev, seed_ew]],
    ids=["ev", "rsi_mfi", "ret", "ew", "ev_ew"],
)
def test_stock_detail_with_partial_analyses(open_page, seed_function_list):
    for seed_function in seed_function_list:
        seed_function("AAA")
    app_obj = open_page("0_stock", user_id=1, stock_detail="AAA")
    assert not app_obj.exception
    assert "Dettagli per AAA Co" in page_text(app_obj)
    assert "Aggiorna segnali" in button_label_list(app_obj)


@pytest.mark.parametrize("missing", ["rsi_mfi", "ret"])
def test_index_detail_with_partial_analyses(open_page, missing):
    seed_ew("^GSPC")
    if missing != "rsi_mfi":
        seed_rsi_mfi("^GSPC")
    if missing != "ret":
        seed_ret("^GSPC")
    app_obj = open_page("0_equity_index", user_id=1, stock_detail="^GSPC")
    assert not app_obj.exception
    assert "Dettagli per ^GSPC Co" in page_text(app_obj)


@pytest.mark.parametrize(
    ("page", "ticker"), [("0_stock", "AAA"), ("0_equity_index", "^GSPC")]
)
def test_detail_when_latest_ret_analysis_has_no_trades(open_page, page, ticker):
    seed_full(ticker)
    seed_ret(
        ticker,
        analysisDate=datetime(2026, 7, 1),
        retStrategy=0.0,
        nTrades=0,
        suggestion=None,
        lastTradeDate=None,
        lastTradePrice=None,
    )
    assert not open_page(page, user_id=1, stock_detail=ticker).exception


@pytest.mark.parametrize("page", [*OPEN_PAGE_LIST, "0_login", "3_watchlist"])
def test_page_opened_from_its_url(service_obj, page):
    """New session on a page (bookmark, browser refresh), without app.py first."""
    app_obj = AppTest.from_file(str(APP_PATH / "app.py"), default_timeout=30)
    assert not app_obj.switch_page(f"pages/{page}.py").run().exception


#########################
#### Search #############
#########################
@pytest.fixture
def fake_search(monkeypatch):
    monkeypatch.setattr(cmd_cli, "Company", FakeCompany)


def _search(open_page):
    app_obj = open_page("1_search", user_id=1)
    fill(app_obj, {"Azienda": "new"})
    return click(app_obj, "Cerca")


def _add_label_list(app_obj) -> list[str]:
    return [b for b in button_label_list(app_obj) if b == "Aggiungi ai preferiti"]


def test_search_adds_and_analyses_new_ticker(open_page, service_obj):
    _seed_lists()
    app_obj = _search(open_page)
    app_obj.selectbox[0].select("NEW.MI").run()
    list_box_obj = app_obj.selectbox[1]
    assert list_box_obj.options == ["Mia", "Altra"]
    list_box_obj.select(11)
    app_obj = click(app_obj, "Aggiungi ai preferiti")
    assert not app_obj.exception
    assert app_obj.header[0].value == "Watchlist"
    assert _favourite_set() == FAVOURITE_SET | {(1, 11, "NEW.MI")}
    service_obj.backtest_all.assert_called_once_with(ticker="NEW.MI", user_id=1)
    service_obj.update_all.assert_not_called()


def test_search_does_not_analyse_saved_ticker(open_page, service_obj):
    _seed_lists()
    seed_full("NEW.MI")
    app_obj = click(_search(open_page), "Aggiungi ai preferiti")
    assert not app_obj.exception
    assert (1, 10, "NEW.MI") in _favourite_set()
    service_obj.backtest_all.assert_not_called()
    service_obj.update_all.assert_not_called()


def test_search_ticker_in_every_list(open_page):
    _seed_lists()
    app_obj = _search(open_page)
    app_obj = app_obj.selectbox[0].select("AAA").run()
    assert "già aggiunta in tutte" in page_text(app_obj)
    assert _add_label_list(app_obj) == []


def test_search_without_lists_offers_to_create_one(open_page):
    seed_user(1, "one@x.it")
    app_obj = _search(open_page)
    assert "Crea una lista" in page_text(app_obj)
    fill(app_obj, {"Nome lista": "Prima"})
    app_obj = click(app_obj, "Crea")
    assert not app_obj.exception
    assert list(read_table(models.Lists)["listName"]) == ["Prima"]
    assert len(_add_label_list(app_obj)) == 1


def test_search_without_results(open_page, monkeypatch):
    seed_user(1, "one@x.it")
    monkeypatch.setattr(FakeCompany, "search_df", FakeCompany.search_df.iloc[:0, :0])
    app_obj = _search(open_page)
    assert not app_obj.exception
    assert "Nessun titolo trovato" in page_text(app_obj)


#########################
#### Watchlist ##########
#########################
def test_watchlist_shows_only_own_lists(open_page):
    _seed_lists()
    seed_full("AAA")
    app_obj = open_page("3_watchlist", user_id=1)
    assert not app_obj.exception
    assert [e.label for e in app_obj.expander] == [
        "Lista: Mia",
        "Lista: Altra",
        "Crea una nuova lista",
    ]
    text = page_text(app_obj)
    assert "BBB" in text and "ZZZ" not in text
    assert "Prezzo da DCF: 125.5" in text
    assert "Analisi non ancora disponibile" in text  # BBB


def test_remove_favourite_only_from_that_list(open_page):
    _seed_lists()
    app_obj = open_page("3_watchlist", user_id=1)
    app_obj = app_obj.button(key="button_remove_10_AAA").click().run()
    assert not app_obj.exception
    assert _favourite_set() == FAVOURITE_SET - {(1, 10, "AAA")}


def test_delete_list_keeps_other_rows(open_page):
    _seed_lists()
    app_obj = open_page("3_watchlist", user_id=1)
    app_obj = app_obj.button(key="delete_10").click().run()
    assert not app_obj.exception
    assert _favourite_set() == FAVOURITE_SET - {(1, 10, "AAA"), (1, 10, "BBB")}
    assert set(read_table(models.Lists)["id"]) == {11, 20}


def test_update_list_messages_and_reload(open_page, service_obj):
    """AAA is updated, BBB has no parameters and fails: only a short message."""
    _seed_lists()
    seed_full("AAA")
    service_obj.backtest_all.side_effect = RuntimeError("secret internals")
    app_obj = open_page("3_watchlist", user_id=1)
    app_obj = app_obj.button(key="update_signals_list_10").click().run()
    assert not app_obj.exception
    assert service_obj.update_all.call_args.kwargs["ticker"] == "AAA"
    service_obj.backtest_all.assert_called_once_with(ticker="BBB", user_id=1)
    text = page_text(app_obj)
    assert "BBB: aggiornamento non riuscito" in text
    assert "Traceback" not in text and "secret internals" not in text
    #: shown once
    assert "aggiornamento non riuscito" not in page_text(app_obj.run())


def test_recompute_list(open_page, service_obj):
    _seed_lists()
    seed_full("AAA")
    app_obj = open_page("3_watchlist", user_id=1)
    app_obj.button(key="recompute_list_10").click().run()
    ticker_list = [c.kwargs["ticker"] for c in service_obj.backtest_all.call_args_list]
    assert ticker_list == ["AAA", "BBB"]
    service_obj.update_all.assert_not_called()


def test_watchlist_detail_button(open_page):
    _seed_lists()
    seed_full("AAA")
    app_obj = open_page("3_watchlist", user_id=1)
    app_obj = app_obj.button(key="details_stock_11_AAA").click().run()
    assert not app_obj.exception
    assert "Dettagli per AAA Co" in page_text(app_obj)


@pytest.mark.parametrize("name", ["", "   ", "Mia"])
def test_create_list_rejects_empty_and_duplicate(open_page, name):
    _seed_lists()
    app_obj = open_page("3_watchlist", user_id=1)
    fill(app_obj, {"Nome lista": name})
    click(app_obj, "Crea")
    assert len(read_table(models.Lists)) == 3


def test_same_list_name_of_another_user(open_page):
    _seed_lists()
    app_obj = open_page("3_watchlist", user_id=1)
    fill(app_obj, {"Nome lista": "Segreta"})
    click(app_obj, "Crea")
    lists_df = read_table(models.Lists, filter_dict={"listName": "Segreta"})
    assert set(lists_df["userId"]) == {1, 2}


@pytest.mark.parametrize(
    "seed_function_list",
    [[seed_ev], [seed_rsi_mfi], [seed_ret, seed_trades], [seed_ew]],
    ids=["ev", "rsi_mfi", "ret_trades", "ew"],
)
def test_watchlist_with_partial_analyses(open_page, seed_function_list):
    _seed_lists()
    for seed_function in seed_function_list:
        seed_function("AAA")
    app_obj = open_page("3_watchlist", user_id=1)
    assert not app_obj.exception
    assert "No info" in page_text(app_obj)
