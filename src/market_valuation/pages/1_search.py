import pandas as pd
import streamlit as st
from pages.utils import (
    check_login,
    set_sidebar,
    show_add_to_list,
    show_update_messages,
)

from market_valuation.company import Company
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter

#: Set page
st.set_page_config(page_title="Ricerca")
st.header("Ricerca ticker")
#: Check login
check_login()
#: Set sidebar
set_sidebar()
show_update_messages()

with st.form("search_ticker"):
    company_name = st.text_input("Azienda")
    if st.form_submit_button("Cerca"):
        company_obj = Company(gateway=YahooQueryAdapter())
        #: Kept in session: the page reruns when a result is selected
        st.session_state["search_result_df"] = company_obj.find_ticker(company_name)

search_result_df = st.session_state.get("search_result_df")
if search_result_df is None:
    st.write("Cerca un'azienda per aggiungerla ai tuoi preferiti")
elif search_result_df.empty or "symbol" not in search_result_df:
    st.warning("Nessun titolo trovato")
else:
    st.dataframe(search_result_df, hide_index=True)
    result_df = search_result_df.drop_duplicates("symbol").set_index("symbol")
    ticker = st.selectbox("Titolo da aggiungere ai preferiti", options=result_df.index)
    short_name = (
        result_df.loc[ticker, "shortname"] if "shortname" in result_df else ticker
    )
    show_add_to_list(
        user_id=int(st.session_state["user_id"]),
        ticker=ticker,
        short_name=ticker if pd.isna(short_name) else short_name,
    )
