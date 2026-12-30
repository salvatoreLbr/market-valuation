from datetime import datetime

import pandas as pd
import streamlit as st
from pages.utils import (
    EQUITY_INDEX,
    set_sidebar,
    show_analyse_button,
    show_investment_alert_banner,
    show_out_of_sample,
    show_returns_distribution,
    show_user_actions,
)

from market_valuation.chart import (
    create_bar_chart,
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
if "equity_index_df" in st.session_state:
    equity_index_df = st.session_state["equity_index_df"]
else:
    equity_index_df = pd.DataFrame()

#: Show detail about stock
if stock_to_focus is not None:
    stocks_selection_df = st.session_state["stock_analytics_df"]
    stocks_selection_df = stocks_selection_df.loc[
        stocks_selection_df["Ticker"] == stock_to_focus
    ].reset_index(drop=True)
    if stocks_selection_df.shape[0] > 0:
        #: Get trades table
        trades_df = st.session_state["trades_df"]
        trades_df = trades_df.loc[trades_df.ticker == stock_to_focus].reset_index(
            drop=True
        )

        #: Set container
        with st.container(border=True):
            short_name = stocks_selection_df.loc[
                stocks_selection_df.Ticker == stock_to_focus, "Società"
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
            #: Not available for ETFs, indices or without balance sheet data
            analysis_date_ev = stocks_selection_df["Data analisi EV"].values[0]
            has_fair_value = not pd.isna(analysis_date_ev)
            if has_fair_value:
                max_date_analysis_dt = datetime.strptime(
                    analysis_date_ev, "%Y-%m-%d"
                ).date()
                historic_prices_filtered_df = historic_prices_df.loc[
                    historic_prices_df.date <= max_date_analysis_dt
                ]
            else:
                historic_prices_filtered_df = historic_prices_df.copy()

            if has_fair_value and stock_to_focus not in EQUITY_INDEX:
                #### EV
                st.divider()
                with st.container():
                    st.info(
                        """In questa sezione utilizziamo il metodo dei flussi di cassa scontati (DCF) per stimare il valore intrinseco di un'azione. Analizziamo i flussi di cassa futuri previsti dell'azienda, scontandoli al tasso WACC.\n  I dati finanziari utilizzati per la stima provengono da Yahoo Finance"""
                    )
                    first_price_col, last_price_col, ret_buy_hold_col = st.columns(3)
                    first_price = round(
                        historic_prices_filtered_df["close"].values[0], 2
                    )
                    first_date = historic_prices_filtered_df["date"].values[0]
                    with first_price_col:
                        st.markdown("###### Prezzo iniziale")
                        st.text(f"""{first_price} al {first_date}""")
                    last_price = round(
                        historic_prices_filtered_df["close"].values[-1], 2
                    )
                    last_date = historic_prices_filtered_df["date"].values[-1]
                    with last_price_col:
                        st.markdown("###### Ultimo prezzo")
                        st.text(f"""{last_price} al {last_date}""")
                    ret_buy_hold = round((last_price / first_price - 1) * 100, 2)
                    with ret_buy_hold_col:
                        st.markdown("###### Rendimento Buy & Hold")
                        st.text(f"""{ret_buy_hold}%""")
                with st.container():
                    fair_price_col, pe_col = st.columns(2)
                    fair_price = round(
                        stocks_selection_df["Prezzo Fair Value"].values[0], 2
                    )
                    analysis_date = stocks_selection_df["Data analisi EV"].values[0]
                    with fair_price_col:
                        st.markdown("###### Prezzo stimato (EV)")
                        st.text(f"""{fair_price} al {analysis_date}""")
                    price_earnings = stocks_selection_df["Price/Earnings"].values[0]
                    with pe_col:
                        st.markdown("###### Forward P/E")
                        st.text(f"""{price_earnings}""")
            else:
                st.info("Fair value non disponibile per questo titolo")

            #: Grafico con le variabili di bilancio
            data_simulation_ev_df = st.session_state["data_simulation_ev_df"]
            if stock_to_focus in data_simulation_ev_df["ticker"].values:
                data_simulation_ev_df = data_simulation_ev_df.loc[
                    data_simulation_ev_df["ticker"] == stock_to_focus
                ].reset_index(drop=True)
                with st.expander(
                    "Clicca per osservare le variabili di bilancio utilizzate per il calcolo del DCF"
                ):
                    with st.container():
                        roc_incr_col, plowback_ratio_col = st.columns([1, 1])
                        with roc_incr_col:
                            with st.container(border=True):
                                st.write("**RoC Incrementale**")
                                st.latex(
                                    r"""ROC_{Incrementale} = \frac{\Delta \text{NOPAT}}{\text{Capitale Reinvestito}}"""
                                )
                                st.write(
                                    "*L'Incremental Return on Capital* misura la redditività generata dai nuovi investimenti effettuati da un'azienda in un determinato periodo"
                                )
                                roc_incr_value = data_simulation_ev_df.loc[
                                    data_simulation_ev_df["year"]
                                    == data_simulation_ev_df["year"].max(),
                                    "rocIncr",
                                ].values[0]
                                st.write(f"\nValore: {round(roc_incr_value * 100, 2)}%")
                        with plowback_ratio_col:
                            with st.container(border=True):
                                st.write("**Plowback ratio**")
                                st.write(
                                    "Il *Plowback Ratio* indica la proporzione di utile netto che viene trattenuta e reinvestita"
                                )
                                plowback_ratio_value = data_simulation_ev_df.loc[
                                    data_simulation_ev_df["year"]
                                    == data_simulation_ev_df["year"].max(),
                                    "plowbackRatio",
                                ].values[0]
                                st.write(
                                    f"\nValore: {round(plowback_ratio_value * 100, 2)}%"
                                )
                    with st.container():
                        wacc_col, growth_r_col = st.columns([1, 1])
                        with wacc_col:
                            with st.container(border=True):
                                st.write("**WACC**")
                                st.write(
                                    "Si tratta del costo medio ponderato del capitale (di rischio e di debito)"
                                )
                                wacc_value = data_simulation_ev_df.loc[
                                    data_simulation_ev_df["year"]
                                    == data_simulation_ev_df["year"].max(),
                                    "wacc",
                                ].values[0]
                                st.write(f"\nValore: {round(wacc_value * 100, 2)}%")
                        with growth_r_col:
                            with st.container(border=True):
                                st.write("**Growth Rate**")
                                st.write(
                                    "Il *growth rate* è dato dal prodotto tra il plowback ratio ed RoC incrementale"
                                )
                                growth_rate = data_simulation_ev_df.loc[
                                    data_simulation_ev_df["year"]
                                    == data_simulation_ev_df["year"].max(),
                                    "growthRate",
                                ].values[0]
                                st.write(f"\nValore: {round(growth_rate * 100, 2)}%")

                    with st.container():
                        obj_chart = create_bar_chart(
                            df=data_simulation_ev_df,
                            field_y_axis=["revenues", "costs"],
                            field_x_axis="year",
                            title="Ricavi e costi per anno (valori in migliaia)",
                        )
                        st.plotly_chart(obj_chart)
                        st.divider()
                        obj_chart = create_bar_chart(
                            df=data_simulation_ev_df,
                            field_y_axis=["ebit", "ebitda"],
                            field_x_axis="year",
                            title="EBIT ed EBITDA per anno (valori in migliaia)",
                        )
                        st.plotly_chart(obj_chart)
                        obj_chart = create_bar_chart(
                            df=data_simulation_ev_df,
                            field_y_axis=["fcf"],
                            field_x_axis="year",
                            title="Free Cash Flow per anno (valori in migliaia)",
                        )
                        st.plotly_chart(obj_chart)
            else:
                st.write("Non è disponibile lo storico delle variabili di bilancio")

            #: Distribuzione rendimenti
            if historic_prices_filtered_df.shape[0] > 0:
                st.divider()
                st.markdown("#### Distribuzione dei rendimenti")
                show_returns_distribution(historic_prices_filtered_df)

            ###### MFI
            st.divider()
            with st.expander("Clicca qui per visualizzare dettagli sull'analisi MFI"):
                max_date_analysis_mfi = stocks_selection_df[
                    "Data analisi RSI/MFI"
                ].values[0]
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
                    show_out_of_sample(stock_to_focus, "MFI")
                    if idx_mfi.sum() > 0:
                        with st.container():
                            n_trade_mfi_col, ret_mfi_col, mean_ret_mfi_col = st.columns(
                                3
                            )
                            with ret_mfi_col:
                                ret_strategy_mfi = stocks_selection_df[
                                    "Rendimento strategia MFI"
                                ].values[0]
                                st.markdown("###### Rendimento strategia MFI")
                                st.text(f"""{ret_strategy_mfi}""")
                            with n_trade_mfi_col:
                                st.markdown("###### # Trade MFI")
                                st.text(
                                    """{}""".format(
                                        stocks_selection_df["# Trade MFI"].values[0]
                                    )
                                )
                            with mean_ret_mfi_col:
                                mean_trade_mfi = stocks_selection_df[
                                    "Rendimento medio trade MFI"
                                ].values[0]
                                st.markdown("###### Rendimento medio trade MFI")
                                st.text(f"""{mean_trade_mfi}""")
                        with st.container():
                            last_trade_date_mfi = stocks_selection_df[
                                "tradeDate_MFI"
                            ].values[0]
                            last_trade_mfi = stocks_selection_df["trade_MFI"].values[0]
                            last_price_mfi = round(
                                stocks_selection_df["tradePrice_MFI"].values[0], 2
                            )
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
                                #: show trade dataframe
                                trade_mfi_df = trades_df.loc[
                                    idx_mfi, ["date_trade", "type_trade", "price_trade"]
                                ].reset_index(drop=True)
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
                max_date_analysis_rsi = stocks_selection_df[
                    "Data analisi RSI/MFI"
                ].values[0]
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
                    show_out_of_sample(stock_to_focus, "RSI")
                    if idx_rsi.sum() > 0:
                        with st.container():
                            n_trade_rsi_col, ret_rsi_col, mean_ret_rsi_col = st.columns(
                                3
                            )
                            with ret_rsi_col:
                                ret_strategy_rsi = stocks_selection_df[
                                    "Rendimento strategia RSI"
                                ].values[0]
                                st.markdown("###### Rendimento strategia RSI")
                                st.text(f"""{ret_strategy_rsi}""")
                            with n_trade_rsi_col:
                                st.markdown("###### # Trade RSI")
                                st.text(
                                    """{}""".format(
                                        stocks_selection_df["# Trade RSI"].values[0]
                                    )
                                )
                            with mean_ret_rsi_col:
                                mean_trade_rsi = stocks_selection_df[
                                    "Rendimento medio trade RSI"
                                ].values[0]
                                st.markdown("###### Rendimento medio trade RSI")
                                st.text(f"""{mean_trade_rsi}""")
                        with st.container():
                            #: Show last trade RSI
                            last_trade_date_rsi = stocks_selection_df[
                                "tradeDate_RSI"
                            ].values[0]
                            last_trade_rsi = stocks_selection_df["trade_RSI"].values[0]
                            last_price_rsi = round(
                                stocks_selection_df["tradePrice_RSI"].values[0], 2
                            )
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
                                trade_rsi_df = trades_df.loc[
                                    idx_rsi, ["date_trade", "type_trade", "price_trade"]
                                ].reset_index(drop=True)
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
                analysis_date_RET = stocks_selection_df["Data analisi RET"].values[0]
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
                    show_out_of_sample(stock_to_focus, "RET")
                    if idx_trade_ret.sum() > 0:
                        #: Show results
                        with st.container():
                            n_trade_ret_col, ret_ret_col, mean_ret_ret_col = st.columns(
                                3
                            )
                            with ret_ret_col:
                                ret_strat_RET = stocks_selection_df[
                                    "Rendimento strategia RET"
                                ].values[0]
                                st.markdown("###### Rendimento strategia")
                                st.text(f"""{ret_strat_RET}""")
                            with n_trade_ret_col:
                                n_trades = round(
                                    stocks_selection_df["# Trade RET"].values[0], 0
                                )
                                st.markdown("###### # Trade ret")
                                st.text(f"""{n_trades}""")
                            with mean_ret_ret_col:
                                st.markdown("###### Rendimento medio trade ret")
                                st.text(
                                    f"""{round(float(ret_strat_RET[:-1]) / n_trades, 2)}%"""
                                )
                        with st.container():
                            suggestion_RET = stocks_selection_df[
                                "Suggerimento RET"
                            ].values[0]
                            last_trade_Date_RET = stocks_selection_df[
                                "Data ultimo trade RET"
                            ].values[0]
                            last_trade_Price_RET = stocks_selection_df[
                                "lastTradePriceRET"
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
                                trades_ret_df = trades_df.loc[
                                    idx_trade_ret,
                                    ["date_trade", "type_trade", "price_trade"],
                                ].reset_index(drop=True)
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
                analysis_date_ew = stocks_selection_df["Data analisi EW"].values[0]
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
                    show_out_of_sample(stock_to_focus, "EW")
                    if idx_trade_ew.sum() > 0:
                        #: Show results
                        with st.container():
                            n_trade_ew_col, ret_ew_col, mean_ret_ew_col = st.columns(3)
                        with ret_ew_col:
                            ret_strat_ew = stocks_selection_df[
                                "Rendimento strategia EW"
                            ].values[0]
                            st.markdown("###### Rendimento strategia")
                            st.text(f"""{ret_strat_ew}""")
                        with n_trade_ew_col:
                            n_trades = round(
                                stocks_selection_df["# Trade EW"].values[0], 0
                            )
                            st.markdown("###### # Trade ret")
                            st.text(f"""{n_trades}""")
                        with mean_ret_ew_col:
                            st.markdown("###### Rendimento medio trade ret")
                            st.text(
                                f"""{round(float(ret_strat_ew[:-1]) / n_trades, 2)}%"""
                            )
                        with st.container():
                            suggestion_ew = stocks_selection_df["tradeDate_EW"].values[
                                0
                            ]
                            last_trade_Date_ew = stocks_selection_df["trade_EW"].values[
                                0
                            ]
                            last_trade_Price_ew = round(
                                stocks_selection_df["tradePrice_EW"].values[0], 2
                            )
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
                                trade_ew_df = trades_df.loc[
                                    idx_trade_ew,
                                    ["date_trade", "type_trade", "price_trade"],
                                ].reset_index(drop=True)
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
        show_analyse_button(user_id=user_id, ticker=stock_to_focus)
else:
    st.warning("Nessuna azione selezionata")

show_investment_alert_banner()
