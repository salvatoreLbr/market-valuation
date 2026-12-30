import pandas as pd
import streamlit as st
from pages.utils import (
    set_sidebar,
    show_investment_alert_banner,
    show_out_of_sample,
    show_returns_distribution,
    show_user_actions,
    to_date,
)

from market_valuation.chart import (
    draw_stock_price_chart,
)
from market_valuation.company import Company
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter

#: Set page
st.set_page_config(page_title="Dettaglio azione")
#: Set sidebar
set_sidebar()

#: Get user_id
user_id = st.session_state["user_id"] if "user_id" in st.session_state.keys() else None

#: Get stock for showing details
if "stock_detail" in st.session_state.keys():
    stock_to_focus = st.session_state["stock_detail"]
else:
    stock_to_focus = None

#: Get equity market evaluation
if "equity_index_full_df" in st.session_state:
    equity_index_df = st.session_state["equity_index_full_df"]
else:
    equity_index_df = pd.DataFrame()

#: Show detail about stock
if stock_to_focus is not None:
    equity_index_df = equity_index_df.loc[
        equity_index_df["ticker"] == stock_to_focus
    ].reset_index(drop=True)
    if equity_index_df.shape[0] > 0:
        #: Get trades table
        trades_df = st.session_state["trades_df"]
        trades_df = trades_df.loc[trades_df.ticker == stock_to_focus].reset_index(
            drop=True
        )
        trades_df["tradePrice"] = pd.to_numeric(trades_df["tradePrice"]).round(2)

        #: Set container
        with st.container(border=True):
            short_name = equity_index_df.loc[
                equity_index_df["ticker"] == stock_to_focus, "shortName_elliott_waves"
            ].values[0]
            st.subheader(f"Dettagli per {short_name}")
            st.write(f"Ticker: {stock_to_focus}")

            #: Rename fields for all trades
            trades_df = trades_df.rename(
                columns={
                    "tradeDate": "date_trade",
                    "trade": "type_trade",
                    "tradePrice": "price_trade",
                }
            )
            #: Get historic prices
            company_obj = Company(gateway=YahooQueryAdapter(), ticker=stock_to_focus)
            historic_prices_df = company_obj.get_historical_prices(
                ticker=stock_to_focus, period="max"
            )
            max_date_analysis_dt = equity_index_df["analysisDate"].values[0]
            max_date_analysis_dt = to_date(max_date_analysis_dt)
            if max_date_analysis_dt is not None:
                historic_prices_filtered_df = historic_prices_df.loc[
                    historic_prices_df.date <= max_date_analysis_dt
                ]
            else:
                historic_prices_filtered_df = historic_prices_df.copy()

            #: Distribuzione rendimenti
            if historic_prices_filtered_df.shape[0] > 0:
                st.divider()
                st.markdown("#### Distribuzione dei rendimenti")
                show_returns_distribution(historic_prices_filtered_df)

            ###### MFI
            st.divider()
            with st.expander("Clicca qui per visualizzare dettagli sull'analisi MFI"):
                max_date_analysis_mfi = max_date_analysis_dt
                if pd.isna(max_date_analysis_mfi):
                    st.warning(
                        "Analisi backtesting MFI non effettuata per questa azione"
                    )
                else:
                    st.info(
                        "In questa sezione attraverso il backtesting, testiamo diverse strategie di trading che utilizzano l'indicatore MFI.\n  Utilizzando la serie storica dell'azione, vengono simulate operazioni di acquisto e vendita in base al segnale generato dall'indicatore. Nel backtesting variamo i parametri degli indicatori per trovare la combinazione che produce il rendimento più elevato nel primo 70% dello storico; il restante 30% serve a verificarla."
                    )
                    st.write(
                        "Di seguito la performance ottenuta con la migliore combinazione di parametri"
                    )
                    st.markdown("#### Strategia basata sul MFI")
                    st.write(f"Analisi aggiornata al {max_date_analysis_mfi}")
                    idx_mfi = trades_df.indicator == "MFI"
                    trade_mfi_df = trades_df.loc[
                        idx_mfi, ["date_trade", "type_trade", "price_trade"]
                    ].reset_index(drop=True)
                    show_out_of_sample(stock_to_focus, "MFI")
                    if idx_mfi.sum() > 0:
                        with st.container():
                            n_trade_mfi_col, ret_mfi_col, mean_ret_mfi_col = st.columns(
                                3
                            )
                            with ret_mfi_col:
                                ret_strategy_mfi = equity_index_df[
                                    "maxStrategyRetMFI"
                                ].values[0]
                                st.markdown("###### Rendimento strategia MFI")
                                st.text(f"""{round(ret_strategy_mfi * 100, 2)}%""")
                            with n_trade_mfi_col:
                                st.markdown("###### # Trade MFI")
                                st.text(
                                    """{}""".format(
                                        int(equity_index_df["nTradeMFI"].values[0])
                                    )
                                )
                            with mean_ret_mfi_col:
                                mean_trade_mfi = (
                                    trade_mfi_df["price_trade"]
                                    / trade_mfi_df["price_trade"].shift(1)
                                    - 1
                                )
                                st.markdown("###### Rendimento medio trade MFI")
                                st.text(f"""{round(mean_trade_mfi.mean() * 100, 2)}%""")
                        with st.container():
                            last_trade_date_mfi = equity_index_df[
                                "lastDateTradeMFI"
                            ].values[0]
                            last_trade_mfi = trade_mfi_df.iloc[-1, 1]
                            last_price_mfi = round(trade_mfi_df.iloc[-1, 2], 2)
                            if last_trade_date_mfi is not None:
                                st.info(
                                    f"L'ultima indicazione è {last_trade_mfi} del giorno {last_trade_date_mfi} al prezzo di {last_price_mfi}"
                                )
                            else:
                                st.write(
                                    "Non ci sono trade passati per questa strategia e questa azione"
                                )
                        with st.container():
                            _, trades_mfi_col, _ = st.columns([0.25, 0.5, 0.25])
                            with trades_mfi_col:
                                trade_mfi_df.columns = ["Data", "Operazione", "Prezzo"]
                                st.dataframe(
                                    trade_mfi_df,
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        with st.container():
                            #: Chart mfi
                            historic_prices_filtered_mfi_df = historic_prices_df.loc[
                                historic_prices_df.date <= max_date_analysis_mfi
                            ]
                            trade_mfi_df.columns = [
                                "date_trade",
                                "type_trade",
                                "price_trade",
                            ]
                            obj_chart = draw_stock_price_chart(
                                historic_prices_filtered_mfi_df, trade_mfi_df
                            )
                            st.pyplot(obj_chart)
                            st.warning(
                                "I risultati del backtesting non garantiscono performance future. Le strategie di trading basate su indicatori tecnici comportano rischi e le performance passate non sono indicative dei risultati futuri."
                            )
                    else:
                        st.write(
                            "Ad oggi l'indicatore non ha mai segnalato un buy sull'azione"
                        )

            ###### RSI
            st.divider()
            with st.expander(
                "Clicca qui per visualizzare ulteriori dettagli per l'indicatore RSI"
            ):
                max_date_analysis_rsi = max_date_analysis_dt
                if pd.isna(max_date_analysis_rsi):
                    st.warning(
                        "Analisi backtesting RSI non effettuata per questa azione"
                    )
                else:
                    st.info(
                        "In questa sezione attraverso il backtesting, testiamo diverse strategie di trading che utilizzano l'indicatore RSI.\n  Utilizzando la serie storica dell'azione, vengono simulate operazioni di acquisto e vendita in base al segnale generato dall'indicatore. Nel backtesting variamo i parametri degli indicatori per trovare la combinazione che produce il rendimento più elevato nel primo 70% dello storico; il restante 30% serve a verificarla."
                    )
                    st.write(
                        "Di seguito la performance ottenuta con la migliore combinazione di parametri"
                    )
                    st.markdown("#### Strategia basata sul RSI")
                    st.write(f"Analisi aggiornata al {max_date_analysis_rsi}")
                    idx_rsi = trades_df.indicator == "RSI"
                    trade_rsi_df = trades_df.loc[
                        idx_rsi, ["date_trade", "type_trade", "price_trade"]
                    ].reset_index(drop=True)
                    show_out_of_sample(stock_to_focus, "RSI")
                    if idx_rsi.sum() > 0:
                        with st.container():
                            n_trade_rsi_col, ret_rsi_col, mean_ret_rsi_col = st.columns(
                                3
                            )
                            with ret_rsi_col:
                                ret_strategy_rsi = equity_index_df[
                                    "maxStrategyRetRSI"
                                ].values[0]
                                st.markdown("###### Rendimento strategia RSI")
                                st.text(f"""{round(ret_strategy_rsi * 100, 2)}%""")
                            with n_trade_rsi_col:
                                st.markdown("###### # Trade RSI")
                                st.text(
                                    """{}""".format(
                                        int(equity_index_df["nTradeRSI"].values[0])
                                    )
                                )
                            with mean_ret_rsi_col:
                                mean_trade_rsi = (
                                    trade_rsi_df["price_trade"]
                                    / trade_rsi_df["price_trade"].shift(1)
                                    - 1
                                )
                                st.markdown("###### Rendimento medio trade RSI")
                                st.text(f"""{round(mean_trade_rsi.mean() * 100, 2)}%""")
                        with st.container():
                            #: Show last trade RSI
                            last_trade_date_rsi = equity_index_df[
                                "lastDateTradeMFI"
                            ].values[0]
                            last_trade_rsi = trade_rsi_df.iloc[-1, 1]
                            last_price_rsi = round(trade_rsi_df.iloc[-1, 2], 2)
                            if last_trade_date_rsi is not None:
                                st.info(
                                    f"L'ultima indicazione è {last_trade_rsi} del giorno {last_trade_date_rsi} al prezzo di {last_price_rsi}"
                                )
                            else:
                                st.write(
                                    "Non ci sono trade passati per questa strategia e questa azione"
                                )
                        with st.container():
                            _, trades_rsi_col, _ = st.columns([0.25, 0.5, 0.25])
                            with trades_rsi_col:
                                #: show trade dataframe
                                trade_rsi_df.columns = ["Data", "Operazione", "Prezzo"]
                                st.dataframe(
                                    trade_rsi_df,
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        with st.container():
                            #: Chart rsi
                            historic_prices_filtered_rsi_df = historic_prices_df.loc[
                                historic_prices_df.date <= max_date_analysis_rsi
                            ]
                            trade_rsi_df.columns = [
                                "date_trade",
                                "type_trade",
                                "price_trade",
                            ]
                            obj_chart = draw_stock_price_chart(
                                historic_prices_filtered_rsi_df, trade_rsi_df
                            )
                            st.pyplot(obj_chart)
                            st.warning(
                                "I risultati del backtesting non garantiscono performance future. Le strategie di trading basate su indicatori tecnici comportano rischi e le performance passate non sono indicative dei risultati futuri."
                            )
                    else:
                        st.write(
                            "Ad oggi l'indicatore non ha mai segnalato un buy sull'azione"
                        )

            #: Strategia di trading basata sulla distribuzione dei rendimenti
            st.divider()
            with st.expander(
                "Clicca qui per visualizzare ulteriori dettagli sulla strategia di trading basata sulla distribuzione dei rendimenti (RET)"
            ):
                analysis_date_RET = equity_index_df["analysisDate_ret"].values[0]
                analysis_date_RET = to_date(analysis_date_RET)
                if pd.isna(analysis_date_RET):
                    st.warning(
                        "Backtesting della strategia di trading basata sulla distribuzione dei rendimenti non effettuata"
                    )
                else:
                    st.info(
                        "In questa sezione utilizziamo l'analisi della distribuzione dei rendimenti per identificare modelli e tendenze nel comportamento dell'azione.\n  Calcoliamo i coefficienti della distribuzione dei rendimenti e li confrontiamo con le performance passate per generare segnali di trading.\n  La strategia mira a capitalizzare sui cambiamenti nella volatilità e nella direzione del titolo."
                    )
                    st.markdown("#### Strategia basata su distribuzione dei rendimenti")
                    st.write(f"Analisi aggiornata al {analysis_date_RET}")
                    #: Get trades table for RET strategy
                    idx_trade_ret = trades_df.indicator == "RET"
                    trades_ret_df = trades_df.loc[
                        idx_trade_ret,
                        ["date_trade", "type_trade", "price_trade"],
                    ].reset_index(drop=True)
                    show_out_of_sample(stock_to_focus, "RET")
                    if idx_trade_ret.sum() > 0:
                        #: Show results
                        with st.container():
                            n_trade_ret_col, ret_ret_col, mean_ret_ret_col = st.columns(
                                3
                            )
                            with ret_ret_col:
                                ret_strat_RET = equity_index_df["retStrategy"].values[0]
                                st.markdown("###### Rendimento strategia")
                                st.text(f"""{round(ret_strat_RET * 100, 2)}%""")
                            with n_trade_ret_col:
                                n_trades = round(
                                    equity_index_df["nTrades"].values[0], 0
                                )
                                st.markdown("###### # Trade ret")
                                st.text(f"""{n_trades}""")
                            with mean_ret_ret_col:
                                ret_strat_RET = (
                                    trades_ret_df["price_trade"]
                                    / trades_ret_df["price_trade"].shift(1)
                                    - 1
                                )
                                st.markdown("###### Rendimento medio trade ret")
                                st.text(f"""{round(ret_strat_RET.mean() * 100, 2)}%""")
                        with st.container():
                            suggestion_RET = equity_index_df["suggestion"].values[0]
                            last_trade_Date_RET = equity_index_df[
                                "lastTradeDate"
                            ].values[0]
                            last_trade_Price_RET = equity_index_df[
                                "lastTradePrice"
                            ].values[0]
                            if pd.notna(last_trade_Price_RET):
                                st.info(
                                    f"L'ultima indicazione è {suggestion_RET} del giorno {last_trade_Date_RET} al prezzo di {round(last_trade_Price_RET, 2)}"
                                )
                            else:
                                st.write(
                                    "Non ci sono trade passati per questa strategia e questa azione"
                                )
                        with st.container():
                            _, trades_ret_col, _ = st.columns([0.25, 0.5, 0.25])
                            with trades_ret_col:
                                trades_ret_df.columns = ["Data", "Operazione", "Prezzo"]
                                #: show trade dataframe
                                st.dataframe(
                                    trades_ret_df,
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        with st.container():
                            #: Filter for draw chart until we arrive without updates
                            prices_filtered_df = historic_prices_df.loc[
                                historic_prices_df.date <= analysis_date_RET
                            ]
                            trades_ret_df.columns = [
                                "date_trade",
                                "type_trade",
                                "price_trade",
                            ]
                            obj_chart = draw_stock_price_chart(
                                prices_filtered_df, trades_ret_df
                            )
                            st.pyplot(obj_chart)
                            st.warning(
                                "Le performance passate non sono indicative dei risultati futuri. Le strategie di trading basate sull'analisi della distribuzione dei rendimenti comportano rischi e non garantiscono profitti."
                            )
                    else:
                        st.write(
                            "Ad oggi l'indicatore non ha mai segnalato un buy sull'azione"
                        )

            #: Strategia di trading basata sulla onde di Elliot
            st.divider()
            with st.expander(
                "Clicca qui per visualizzare ulteriori dettagli sulla strategia di trading basata sulle onde di Elliott (EW)"
            ):
                analysis_date_ew = equity_index_df["analysisDate_elliott_waves"].values[
                    0
                ]
                analysis_date_ew = to_date(analysis_date_ew)
                if pd.isna(analysis_date_ew):
                    st.warning(
                        "Backtesting della strategia di trading basata sulle onde di Elliott non effettuata"
                    )
                else:
                    st.info(
                        "In questa sezione utilizziamo le onde di Elliott per identificare i cicli di mercato e prevedere i futuri movimenti dei prezzi. Analizziamo i modelli di onde per determinare i punti di entrata e di uscita, cercando di sfruttare le tendenze e le inversioni."
                    )
                    st.info(
                        "I segnali di trading vengono generati in base all'identificazione delle onde e alla loro posizione all'interno del ciclo di mercato. Cerchiamo segnali di entrata in corrispondenza delle onde impulsive e segnali di uscita in corrispondenza delle onde correttive."
                    )
                    st.markdown("#### Strategia basata sulle onde di Elliott")
                    st.write(f"Analisi aggiornata al {analysis_date_ew}")
                    #: Get trades table for RET strategy
                    idx_trade_ew = trades_df.indicator == "EW"
                    trade_ew_df = trades_df.loc[
                        idx_trade_ew,
                        ["date_trade", "type_trade", "price_trade"],
                    ].reset_index(drop=True)
                    show_out_of_sample(stock_to_focus, "EW")
                    if idx_trade_ew.sum() > 0:
                        #: Show results
                        with st.container():
                            n_trade_ew_col, ret_ew_col, mean_ret_ew_col = st.columns(3)
                        with ret_ew_col:
                            ret_strat_ew = equity_index_df["maxStrategyRetEW"].values[0]
                            st.markdown("###### Rendimento strategia")
                            st.text(f"""{round(ret_strat_ew * 100, 2)}%""")
                        with n_trade_ew_col:
                            n_trades = round(
                                int(equity_index_df["nTradeEW"].values[0]), 0
                            )
                            st.markdown("###### # Trade ret")
                            st.text(f"""{n_trades}""")
                        with mean_ret_ew_col:
                            ret_strat_ew = (
                                trade_ew_df["price_trade"]
                                / trade_ew_df["price_trade"].shift(1)
                                - 1
                            )
                            st.markdown("###### Rendimento medio trade ret")
                            st.text(f"""{round(ret_strat_ew.mean() * 100, 2)}%""")
                        with st.container():
                            suggestion_ew = equity_index_df["suggestionEW"].values[0]
                            last_trade_Date_ew = equity_index_df[
                                "lastDateTradeEW"
                            ].values[0]
                            last_trade_Price_ew = round(trade_ew_df.iloc[-1, 2], 2)
                            if last_trade_Date_ew is not None:
                                st.info(
                                    f"L'ultima indicazione è {suggestion_ew} del giorno {last_trade_Date_ew} al prezzo di {last_trade_Price_ew}"
                                )
                            else:
                                st.write(
                                    "Non ci sono trade passati per questa strategia e questa azione"
                                )
                        with st.container():
                            _, trades_ew_col, _ = st.columns([0.25, 0.5, 0.25])
                            with trades_ew_col:
                                #: show trade dataframe
                                trade_ew_df.columns = ["Data", "Operazione", "Prezzo"]
                                st.dataframe(
                                    trade_ew_df,
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        with st.container():
                            #: Chart rsi
                            historic_prices_filtered_ew_df = historic_prices_df.loc[
                                historic_prices_df.date <= analysis_date_ew
                            ]
                            trade_ew_df.columns = [
                                "date_trade",
                                "type_trade",
                                "price_trade",
                            ]
                            obj_chart = draw_stock_price_chart(
                                historic_prices_filtered_ew_df, trade_ew_df
                            )
                            st.pyplot(obj_chart)
                            st.warning(
                                "Le performance passate non sono indicative dei risultati futuri. Le strategie di trading basate sulle onde di Elliott comportano rischi e non garantiscono profitti."
                            )
                    else:
                        st.write(
                            "Ad oggi l'indicatore non ha mai segnalato un buy sull'azione"
                        )
            show_user_actions(
                user_id=user_id, ticker=stock_to_focus, short_name=short_name
            )
    else:
        st.warning("Azione non analizzata")
else:
    st.warning("Nessuna azione selezionata")

show_investment_alert_banner()
