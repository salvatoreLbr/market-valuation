import pandas as pd
import streamlit as st
from annotated_text import annotated_text
from pages.utils import (
    check_login,
    set_sidebar,
    show_create_list,
    show_update_buttons,
    show_update_messages,
)

from market_valuation.db.crud import delete_record, get_table
from market_valuation.db.main import get_db
from market_valuation.db.models import (
    Lists,
    Watchlist,
)

#: Set page
st.set_page_config(page_title="Watchlist")
st.header("Watchlist")

#: Check login
check_login()
#: Set sidebar
set_sidebar()
show_update_messages()

#: Strategy -> column with the date of its latest analysis
ANALYSIS_DATE_DICT = {
    "MFI": "Data analisi RSI/MFI",
    "RSI": "Data analisi RSI/MFI",
    "RET": "Data analisi RET",
    "EW": "Data analisi EW",
}


def show_signal(signal: str) -> None:
    """Coloured label: green for buy, red otherwise."""
    if signal.startswith("buy"):
        annotated_text(("buy", "", "#008000"))
    else:
        annotated_text(("sell", "", "#F63366"))


def show_fair_value(stock_series: pd.Series) -> None:
    signal = stock_series["Suggerimento Fair Value"]
    if not isinstance(signal, str):
        st.write("No info")
        return
    st.write(f"Aggiornato al {stock_series['Data analisi EV']}")
    show_signal(signal)
    st.write(f"Prezzo da DCF: {stock_series['Prezzo Fair Value']}")


def show_strategy(stock_series: pd.Series, indicator: str) -> None:
    signal = stock_series[f"Suggerimento {indicator}"]
    if not isinstance(signal, str):
        st.write("No info")
        return
    st.write(f"Aggiornato al {stock_series[ANALYSIS_DATE_DICT[indicator]]}")
    show_signal(signal)
    last_trade_date = stock_series[f"Data ultimo trade {indicator}"]
    if not pd.isna(last_trade_date):
        st.write(f"il {last_trade_date}")
        st.write(f"a {round(stock_series[f'tradePrice_{indicator}'], 2)}")


def remove_from_list(filter_dict: dict) -> None:
    with get_db() as db_session:
        delete_record(db_session=db_session, model=Watchlist, filter_dict=filter_dict)


def show_stock(ticker: str, stock_name: str, id_list: int) -> None:
    """Card of a favourite: actions and latest signal of every strategy."""
    with st.container(border=True):
        ticker_col, name_col, detail_col, remove_col = st.columns(4)
        with ticker_col:
            st.markdown("##### Ticker")
            st.write(ticker)
        with name_col:
            st.markdown("##### Società")
            st.write(stock_name)
        with detail_col:
            if st.button("Dettagli azione", key=f"details_stock_{id_list}_{ticker}"):
                st.session_state["stock_detail"] = ticker
                st.switch_page("pages/0_stock.py")
        with remove_col:
            if st.button(
                "Rimuovi dalla watchlist", key=f"button_remove_{id_list}_{ticker}"
            ):
                remove_from_list(
                    {"userId": user_id, "ticker": ticker, "listId": id_list}
                )
                st.rerun()
        stock_info_df = stock_analytics_df.loc[stock_analytics_df["Ticker"] == ticker]
        if stock_info_df.empty:
            st.write("Analisi non ancora disponibile: aggiorna la lista per calcolarla")
            return
        stock_series = stock_info_df.iloc[0]
        for col, field in zip(st.columns(5), ["EV", *ANALYSIS_DATE_DICT], strict=True):
            with col, st.container(border=True):
                st.markdown(f"##### {field}")
                if field == "EV":
                    show_fair_value(stock_series)
                else:
                    show_strategy(stock_series, field)


#: Get lists and favourites of the user
user_id = int(st.session_state["user_id"])
stock_analytics_df = st.session_state["stock_analytics_df"]
with get_db() as db_session:
    lists_df = get_table(
        db_session=db_session,
        model=Lists,
        filter_dict={"userId": user_id},
        order_by_list=["id"],
    )
    watchlist_df = get_table(
        db_session=db_session,
        model=Watchlist,
        filter_dict={"userId": user_id},
        order_by_list=["id"],
    )

if lists_df.empty:
    st.warning("Non hai ancora creato una lista. Creala di seguito")
else:
    st.write("Di seguito le tue watchlist")
    for id_list, list_name in zip(lists_df["id"], lists_df["listName"], strict=True):
        id_list = int(id_list)
        favourites_df = watchlist_df.loc[watchlist_df["listId"] == id_list]
        with st.expander(f"Lista: {list_name}", expanded=True):
            if favourites_df.empty:
                st.write("La lista è vuota: aggiungi un titolo da 'Cerca azioni'")
            else:
                show_update_buttons(
                    ticker_list=favourites_df["ticker"].to_list(),
                    user_id=user_id,
                    key=f"list_{id_list}",
                )
            for ticker, stock_name in zip(
                favourites_df["ticker"], favourites_df["shortName"], strict=True
            ):
                show_stock(ticker, stock_name, id_list)
            if st.button("Cancella lista", key=f"delete_{id_list}"):
                remove_from_list({"userId": user_id, "listId": id_list})
                with get_db() as db_session:
                    delete_record(
                        db_session=db_session,
                        model=Lists,
                        filter_dict={"userId": user_id, "id": id_list},
                    )
                st.rerun()

st.page_link("pages/1_search.py", label="Cerca un'azione da aggiungere")
st.divider()
#: Create list form
show_create_list(user_id=user_id)
