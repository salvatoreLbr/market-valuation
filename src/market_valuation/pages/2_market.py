import pandas as pd
import streamlit as st
from pages.utils import (
    color_survived,
    set_sidebar,
    set_ticker_stock_page,
    show_update_messages,
    update_tickers,
)

#: Set page
st.set_page_config(page_title="Mercato")

#: Set sidebar
set_sidebar()

show_update_messages()

#: Get user_id
user_id = st.session_state.get("user_id")

#: Get equity market evaluation
if "equity_index_df" in st.session_state:
    equity_index_df = st.session_state["equity_index_df"]
else:
    equity_index_df = pd.DataFrame()

if equity_index_df.shape[0] > 0:
    st.subheader("Principali indici azionari analizzati")
    st.write(
        "In questa sezione è possibile osservare le analisi per i principali indici di mercato mondiali."
    )
    st.dataframe(
        equity_index_df.style.map(
            color_survived,
            subset=[
                "Suggerimento RET",
                "Suggerimento MFI",
                "Suggerimento RSI",
                "Suggerimento EW",
            ],
        ),
        hide_index=True,
    )
    if user_id is not None and st.button(
        "Aggiorna i segnali di tutti gli indici azionari"
    ):
        update_tickers(list(equity_index_df["ticker"].unique()), user_id)
        st.rerun()
    #: Container for switching to detail page
    with st.form(key="focus_on_equity_market"):
        st.write("Inserisci il ticker per il quale vuoi vedere maggiori dettagli")
        #: Create text_input and set stock_detail in st.session_state for 0_stock.py page
        selected_ticker = st.text_input(
            label="Ticker",
            key="equity_ticker_select_in_market_page",
        )
        #: Set detail's stock switch page button
        detail_stock_button = st.form_submit_button(
            "Dettagli Indice", on_click=set_ticker_stock_page
        )
        if detail_stock_button:
            st.switch_page("pages/0_equity_index.py")
    st.divider()
else:
    pass

st.subheader("Azioni analizzate")
st.write(
    "In questa sezione è possibile osservare le azioni per il quale è stato effettuato il backtesting dell'Enterprise Value, degli indicatori di RSI e MFI e della strategia basata sulla distribuzione dei rendimenti (RET _strategy_)."
)
st.write(
    "Dai uno sguardo alla tabella e se hai bisogno di maggiori informazioni su un'azienda digita il suo ticker nel form sotto e clicca il pulsante 'Dettagli azione'"
)

#: For avoiding show label in login page
st.session_state["click_login_button"] = False
stock_analytics_df = st.session_state["stock_analytics_df"].reset_index(drop=True)
FIELDS_TO_SHOW = [
    "Ticker",
    "Società",
    "Rendimento Buy&Hold",
    "Data analisi EV",
    "Prezzo di mercato",
    "Prezzo Fair Value",
    "Suggerimento Fair Value",
    "Rendimento potenziale",
    "Price/Earnings",
    "Data analisi RET",
    "Data ultimo trade RET",
    "Suggerimento RET",
    "Rendimento strategia RET",
    "Rendimento fuori campione RET",
    "# Trade RET",
    "Data analisi RSI/MFI",
    "Data ultimo trade MFI",
    "Suggerimento MFI",
    "Rendimento strategia MFI",
    "Rendimento fuori campione MFI",
    "# Trade MFI",
    "Rendimento medio trade MFI",
    "Gg medi per trade MFI",
    "Data ultimo trade RSI",
    "Suggerimento RSI",
    "Rendimento strategia RSI",
    "Rendimento fuori campione RSI",
    "# Trade RSI",
    "Rendimento medio trade RSI",
    "Gg medi per trade RSI",
    "Data analisi EW",
    "Data ultimo trade EW",
    "Suggerimento EW",
    "Rendimento strategia EW",
    "Rendimento fuori campione EW",
    "# Trade EW",
    "Rendimento medio trade EW",
]

if stock_analytics_df.empty:
    st.warning("Non ci sono azioni interessanti da mostrare")
else:
    stock_analytics_df = stock_analytics_df.loc[
        ~stock_analytics_df["Ticker"].isnull(), FIELDS_TO_SHOW
    ]
    st.dataframe(
        stock_analytics_df.style.map(
            color_survived,
            subset=[
                "Suggerimento Fair Value",
                "Suggerimento RET",
                "Suggerimento MFI",
                "Suggerimento RSI",
                "Suggerimento EW",
            ],
        ),
        hide_index=True,
    )

#: Container for switching to detail page
with st.form(key="select_stock_from_market"):
    st.write("Inserisci il ticker per il quale vuoi vedere maggiori dettagli")
    #: Create text_input and set stock_detail in st.session_state for 0_stock.py page
    selected_ticker = st.text_input(
        label="Ticker",
        key="ticker_select_in_market_page",
    )
    #: Set detail's stock switch page button
    detail_stock_button = st.form_submit_button(
        "Dettagli azione", on_click=set_ticker_stock_page
    )
    if detail_stock_button:
        st.switch_page("pages/0_stock.py")
