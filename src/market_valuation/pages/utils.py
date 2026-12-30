from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from market_valuation.chart import draw_returns_distribution
from market_valuation.cmd_cli import (
    add_to_watchlist,
    backtest_all,
    has_saved_backtest,
    update_all,
)
from market_valuation.db.crud import get_latest, get_table
from market_valuation.db.gateway import DBGateway
from market_valuation.db.main import get_db
from market_valuation.db.models import (
    DataSimulationEV,
    Lists,
    StocksSimulationElliottWaves,
    StocksSimulationEV,
    StocksSimulationRetDistribution,
    StocksSimulationRSIMFI,
    Trades,
    Watchlist,
)
from market_valuation.single_name.analysis_functions import returns_distribution

EQUITY_INDEX = [
    "^DJI",
    "^IXIC",
    "^GSPC",
    "^HSI",
    "^N225",
    "^STOXX50E",
    "^GDAXI",
    "^FCHI",
    "FTSEMIB.MI",
]


def to_datetime(date):
    """
    Converts a numpy datetime64 object to a python datetime object
    Input:
      date - a np.datetime64 object
    Output:
      DATE - a python datetime object
    """
    timestamp = (date - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
    return datetime.utcfromtimestamp(timestamp)


def check_login():
    if "role" in st.session_state.keys():
        if st.session_state.role not in ["user", "admin"]:
            st.switch_page("pages/0_not_logged.py")
        else:
            pass
    else:
        st.switch_page("pages/0_not_logged.py")


def to_date(value):
    """``date`` of a timestamp, None when missing."""
    return None if pd.isna(value) else pd.Timestamp(value).date()


#: Strategies in ``Trades.indicator``
INDICATOR_LIST = ["RSI", "MFI", "RET", "EW"]


def _date_str_series(value_series: pd.Series) -> pd.Series:
    """Dates as YYYY-MM-DD strings, None when missing."""
    str_series = pd.to_datetime(value_series).dt.strftime("%Y-%m-%d")
    return str_series.astype(object).where(str_series.notna(), None)


def _pct_str_series(value_series: pd.Series) -> pd.Series:
    """Fractions as percentage strings, None when missing."""
    return pd.Series(
        [None if pd.isna(value) else _pct(value) for value in value_series],
        index=value_series.index,
        dtype=object,
    )


def _numeric_series(value_series: pd.Series) -> pd.Series:
    """Float series (an all-missing column has dtype object)."""
    return pd.to_numeric(value_series).astype(float)


def _out_of_sample_df(strategy_df_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Out-of-sample results, one row per ticker and strategy."""
    out_of_sample_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "ticker": strategy_df["ticker"],
                    "indicator": indicator,
                    "start_date": strategy_df["oosStartDate"],
                    "ret_strategy": _numeric_series(
                        strategy_df[f"retStrategyOOS{indicator}"]
                    ),
                    "ret_buy_hold": _numeric_series(strategy_df["retBuyHoldOOS"]),
                    "n_trade": _numeric_series(strategy_df[f"nTradeOOS{indicator}"]),
                }
            )
            for indicator, strategy_df in strategy_df_dict.items()
        ],
        ignore_index=True,
    )
    return (
        out_of_sample_df.dropna(subset=["ret_strategy"])
        .drop_duplicates(["ticker", "indicator"])
        .reset_index(drop=True)
    )


def show_out_of_sample(ticker: str, indicator: str) -> None:
    """Result on the prices not used to choose the parameters."""
    st.markdown("###### Verifica fuori campione")
    out_of_sample_df = st.session_state["out_of_sample_df"]
    result_df = out_of_sample_df.loc[
        (out_of_sample_df["ticker"] == ticker)
        & (out_of_sample_df["indicator"] == indicator)
    ]
    if result_df.empty:
        st.write("Non disponibile: usa 'Ricalcola parametri' per calcolarla")
        return
    result_series = result_df.iloc[0]
    strategy_col, buy_hold_col, trade_col = st.columns(3)
    strategy_col.metric("Strategia", _pct(result_series["ret_strategy"]))
    buy_hold_col.metric("Buy & Hold", _pct(result_series["ret_buy_hold"]))
    trade_col.metric("Trade chiusi", int(result_series["n_trade"]))
    st.caption(
        f"Dal {result_series['start_date']}: periodo non usato per scegliere i "
        "parametri, quindi più indicativo del rendimento sull'intero storico. "
        "Rendimenti al netto dei costi di transazione."
    )


def init_session_dataframes():
    """Function for creating temporary session dataframe to increase user experience"""
    #: Update stock_analytics_df table
    if "update_front_end_df" not in st.session_state.keys():
        st.session_state["update_front_end_df"] = True
    else:
        pass
    if st.session_state["update_front_end_df"]:
        #: Latest analysis of each ticker for every strategy (filtered by the DB)
        with get_db() as db_session:
            stocks_ev_df = get_latest(db_session=db_session, model=StocksSimulationEV)
            stocks_elliott_wv_df = get_latest(
                db_session=db_session, model=StocksSimulationElliottWaves
            )
            stocks_ret_df = get_latest(
                db_session=db_session, model=StocksSimulationRetDistribution
            )
            stocks_rsi_mfi_df = get_latest(
                db_session=db_session, model=StocksSimulationRSIMFI
            )
            #: Trades of the latest analysis for each ticker and indicator
            trades_df = get_latest(
                db_session=db_session,
                model=Trades,
                group_by_list=["ticker", "indicator"],
            )
            #: DCF details only for the EV runs shown
            id_run_ev_list = list(stocks_ev_df["idRunEv"].dropna().unique())
            data_simulation_ev_df = get_table(
                db_session=db_session,
                model=DataSimulationEV,
                filter_dict={"idRunEv": id_run_ev_list},
            )
        #: Create dataframe with last trades info for each ticker and indicator
        max_trade_date_df = trades_df.groupby(
            ["ticker", "indicator"], as_index=False
        ).agg({"tradeDate": "max"})
        trades_filtered_df = pd.merge(
            trades_df,
            max_trade_date_df,
            how="inner",
            on=["ticker", "indicator", "tradeDate"],
        )
        trades_filtered_df = trades_filtered_df.loc[
            :,
            ["ticker", "indicator", "trade", "tradeDate", "tradePrice"],
        ].reset_index(drop=True)
        trades_pivoted_df = trades_filtered_df.pivot_table(
            index="ticker",
            columns="indicator",
            values=["tradeDate", "tradePrice", "trade"],
            aggfunc="first",
        ).reset_index()
        trades_pivoted_df.columns = [
            "_".join(col) if col[0] != "ticker" else "ticker"
            for col in trades_pivoted_df.columns
        ]
        #: The pages expect the columns of every indicator, even without trades
        trades_pivoted_df = trades_pivoted_df.reindex(
            columns=[
                "ticker",
                *(
                    f"{field}_{indicator}"
                    for field in ["trade", "tradeDate", "tradePrice"]
                    for indicator in INDICATOR_LIST
                ),
            ]
        )

        out_of_sample_df = _out_of_sample_df(
            {
                "RSI": stocks_rsi_mfi_df,
                "MFI": stocks_rsi_mfi_df,
                "RET": stocks_ret_df,
                "EW": stocks_elliott_wv_df,
            }
        )
        st.session_state["out_of_sample_df"] = out_of_sample_df

        #: Create equity index table
        equity_index_elliott_wv_df = stocks_elliott_wv_df.loc[
            stocks_elliott_wv_df.ticker.isin(EQUITY_INDEX)
        ].reset_index(drop=True)
        equity_index_ret_df = stocks_ret_df.loc[
            stocks_ret_df.ticker.isin(EQUITY_INDEX)
        ].reset_index(drop=True)
        equity_index_rsi_mfi_df = stocks_rsi_mfi_df.loc[
            stocks_rsi_mfi_df.ticker.isin(EQUITY_INDEX)
        ].reset_index(drop=True)
        equity_index_df = pd.merge(
            equity_index_elliott_wv_df,
            equity_index_ret_df,
            how="left",
            on=["ticker"],
            suffixes=["_elliott_waves", "_ret"],
        )
        equity_index_df = pd.merge(
            equity_index_df,
            equity_index_rsi_mfi_df,
            how="left",
            on=["ticker"],
            suffixes=["", "_rsi_mfi"],
        )
        st.session_state["equity_index_full_df"] = equity_index_df
        cols_to_select = [
            "ticker",
            "shortName_elliott_waves",
            "analysisDate_ret",  #: analysisDate of RET
            "lastTradeDate",  #: lastTradeDate of RET
            "suggestion",  #: suggestion of RET
            "analysisDate",  #: analysisDate of RSI/MFI
            "lastDateTradeMFI",
            "suggestionMFI",
            "lastDateTradeRSI",
            "suggestionRSI",
            "analysisDate_elliott_waves",
            "lastDateTradeEW",
            "suggestionEW",
        ]
        equity_index_df = equity_index_df.loc[:, cols_to_select]
        for column in [
            "analysisDate_ret",
            "analysisDate",
            "analysisDate_elliott_waves",
        ]:
            equity_index_df[column] = _date_str_series(equity_index_df[column])
        equity_index_df = equity_index_df.rename(
            columns={
                "shortName_elliott_waves": "Nome",
                "analysisDate_ret": "Data analisi RET",  #: analysisDate of RET
                "lastTradeDate": "Ultimo trade RET",  #: lastTradeDate of RET
                "suggestion": "Suggerimento RET",  #: suggestion of RET
                "analysisDate": "Data analisi MFI/RSI",  #: analysisDate of RSI/MFI
                "lastDateTradeMFI": "Ultimo trade MFI",
                "suggestionMFI": "Suggerimento MFI",
                "lastDateTradeRSI": "Ultimo trade RSI",
                "suggestionRSI": "Suggerimento RSI",
                "analysisDate_elliott_waves": "Data analisi EW",
                "lastDateTradeEW": "Ultimo trade EW",
                "suggestionEW": "Suggerimento EW",
            }
        )
        st.session_state["equity_index_df"] = equity_index_df

        #: Add the tickers without a fair value (indices, ETFs, missing balance
        # sheets), so that their technical strategies are shown
        ticker_name_df = pd.concat(
            [
                strategy_df[["ticker", "shortName"]]
                for strategy_df in (
                    stocks_elliott_wv_df,
                    stocks_ret_df,
                    stocks_rsi_mfi_df,
                )
            ],
            ignore_index=True,
        ).drop_duplicates("ticker")
        ticker_name_df = ticker_name_df.loc[
            ~ticker_name_df["ticker"].isin(stocks_ev_df["ticker"])
        ]
        if not ticker_name_df.empty:
            stocks_ev_df = pd.concat([stocks_ev_df, ticker_name_df], ignore_index=True)

        #: Create stock analytics table
        stock_analytics_df = pd.merge(
            stocks_ev_df,
            stocks_elliott_wv_df,
            how="left",
            on=["ticker"],
            suffixes=["_ev", "_elliott_waves"],
        )
        stock_analytics_df = pd.merge(
            stock_analytics_df,
            stocks_ret_df,
            how="left",
            on=["ticker"],
            suffixes=["", "_ret"],
        )
        stock_analytics_df = pd.merge(
            stock_analytics_df,
            stocks_rsi_mfi_df,
            how="left",
            on=["ticker"],
            suffixes=["", "_rsi_mfi"],
        )
        cols_to_select = [
            "ticker",
            "shortName_ev",
            "retBuyHold_rsi_mfi",
            "analysisDate_ev",
            "idRunEv",
            "lastPrice_ev",
            "priceFromComputedEV",
            "strategyFromEV",
            "pe",
            "analysisDate",  #: analysisDate of RET
            "lastTradeDate",  #: lastTradeDate of RET
            "lastTradePrice",  #: lastTradePrice of RET
            "suggestion",  #: suggestion of RET
            "retStrategy",  #: retStrategy of RET
            "nTrades",  #: nTrades of RET
            "analysisDate_rsi_mfi",
            "lastDateTradeMFI",
            "suggestionMFI",
            "maxStrategyRetMFI",
            "nTradeMFI",
            "meanRetMFI",
            "meanDaysMFI",
            "lastDateTradeRSI",
            "suggestionRSI",
            "maxStrategyRetRSI",
            "nTradeRSI",
            "meanRetRSI",
            "meanDaysRSI",
            "analysisDate_elliott_waves",
            "lastDateTradeEW",
            "suggestionEW",
            "maxStrategyRetEW",
            "nTradeEW",
            "meanRetEW",
        ]
        #: Cast analysisDate_ev field
        stock_analytics_df["analysisDate_ev"] = _date_str_series(
            stock_analytics_df["analysisDate_ev"]
        )
        stock_analytics_df = (
            stock_analytics_df[cols_to_select]
            .sort_values(by=["analysisDate_ev"], ascending=False)
            .reset_index(drop=True)
        )
        stock_analytics_df = pd.merge(
            stock_analytics_df, trades_pivoted_df, how="left", on="ticker"
        )
        #: Cast date
        for column in [
            "analysisDate",
            "analysisDate_rsi_mfi",
            "analysisDate_elliott_waves",
        ]:
            stock_analytics_df[column] = pd.to_datetime(
                stock_analytics_df[column]
            ).dt.date
        #: Cast returns
        for column in [
            "retBuyHold_rsi_mfi",
            "retStrategy",
            "maxStrategyRetMFI",
            "meanRetMFI",
            "maxStrategyRetRSI",
            "meanRetRSI",
            "maxStrategyRetEW",
            "meanRetEW",
        ]:
            stock_analytics_df[column] = _pct_str_series(stock_analytics_df[column])
        #: Cast price
        for column in ["lastPrice_ev", "priceFromComputedEV"]:
            stock_analytics_df[column] = _numeric_series(
                stock_analytics_df[column]
            ).round(2)
        #: Cast n trades
        for column in ["nTrades", "nTradeMFI", "nTradeRSI", "nTradeEW"]:
            stock_analytics_df[column] = (
                _numeric_series(stock_analytics_df[column]).fillna(0).astype(int)
            )
        #: Get last trade price for each strategy
        last_trade_date_df = trades_df.groupby(
            [
                "ticker",
                "indicator",
            ],
            as_index=False,
        ).agg({"tradeDate": "max", "analysisDate": "max", "id": "max"})
        last_trade_price_df = pd.merge(
            last_trade_date_df,
            trades_df,
            how="inner",
            on=["ticker", "indicator", "tradeDate", "analysisDate", "id"],
        )
        last_trade_price_df["suggestion"] = [
            f"{trade} a {round(price, 2)}"
            if trade in ["buy", "sell"] and pd.notna(price)
            else trade
            for trade, price in zip(
                last_trade_price_df["trade"],
                last_trade_price_df["tradePrice"],
                strict=True,
            )
        ]
        #: Add suggestion strategy
        strategy_dict = {
            "RSI": ["ticker", "lastDateTradeRSI"],
            "MFI": ["ticker", "lastDateTradeMFI"],
            "RET": ["ticker", "lastTradeDate"],
            "EW": ["ticker", "lastDateTradeEW"],
        }
        for indicator, keys in strategy_dict.items():
            trade_price_df = last_trade_price_df.loc[
                last_trade_price_df["indicator"] == indicator,
                ["ticker", "tradeDate", "suggestion"],
            ].reset_index(drop=True)
            trade_price_df = trade_price_df.rename(
                columns={"suggestion": "suggestion" + indicator}
            )
            if "suggestion" + indicator in stock_analytics_df.columns:
                stock_analytics_df = stock_analytics_df.drop(
                    "suggestion" + indicator, axis=1
                )
            #: Same dtype for the merge keys, also when a column is all missing
            stock_analytics_df[keys[1]] = stock_analytics_df[keys[1]].astype(object)
            trade_price_df["tradeDate"] = trade_price_df["tradeDate"].astype(object)
            stock_analytics_df = pd.merge(
                stock_analytics_df,
                trade_price_df,
                how="left",
                left_on=keys,
                right_on=["ticker", "tradeDate"],
            )
            stock_analytics_df = stock_analytics_df.drop("tradeDate", axis=1)

        #: Rename fields
        stock_analytics_df["potential_return"] = _pct_str_series(
            stock_analytics_df["priceFromComputedEV"]
            / stock_analytics_df["lastPrice_ev"].replace(0, np.nan)
            - 1
        )
        stock_analytics_df = stock_analytics_df.rename(
            columns={
                "ticker": "Ticker",
                "shortName_ev": "Società",
                "retBuyHold_rsi_mfi": "Rendimento Buy&Hold",
                "analysisDate_ev": "Data analisi EV",
                "lastPrice_ev": "Prezzo di mercato",
                "priceFromComputedEV": "Prezzo Fair Value",
                "strategyFromEV": "Suggerimento Fair Value",
                "potential_return": "Rendimento potenziale",
                "pe": "Price/Earnings",
                "analysisDate": "Data analisi RET",
                "lastTradeDate": "Data ultimo trade RET",
                "lastTradePrice": "lastTradePriceRET",
                "suggestionRET": "Suggerimento RET",
                "retStrategy": "Rendimento strategia RET",
                "nTrades": "# Trade RET",
                "analysisDate_rsi_mfi": "Data analisi RSI/MFI",
                "lastDateTradeMFI": "Data ultimo trade MFI",
                "suggestionMFI": "Suggerimento MFI",
                "maxStrategyRetMFI": "Rendimento strategia MFI",
                "nTradeMFI": "# Trade MFI",
                "meanRetMFI": "Rendimento medio trade MFI",
                "meanDaysMFI": "Gg medi per trade MFI",
                "lastDateTradeRSI": "Data ultimo trade RSI",
                "suggestionRSI": "Suggerimento RSI",
                "maxStrategyRetRSI": "Rendimento strategia RSI",
                "nTradeRSI": "# Trade RSI",
                "meanRetRSI": "Rendimento medio trade RSI",
                "meanDaysRSI": "Gg medi per trade RSI",
                "analysisDate_elliott_waves": "Data analisi EW",
                "lastDateTradeEW": "Data ultimo trade EW",
                "suggestionEW": "Suggerimento EW",
                "maxStrategyRetEW": "Rendimento strategia EW",
                "nTradeEW": "# Trade EW",
                "meanRetEW": "Rendimento medio trade EW",
            }
        )
        #: Out-of-sample return of each strategy
        for indicator in INDICATOR_LIST:
            ret_series = out_of_sample_df.loc[
                out_of_sample_df["indicator"] == indicator
            ].set_index("ticker")["ret_strategy"]
            stock_analytics_df[f"Rendimento fuori campione {indicator}"] = (
                _pct_str_series(stock_analytics_df["Ticker"].map(ret_series))
            )
        #: Set session state variable
        st.session_state["stock_analytics_df"] = stock_analytics_df

        #: Set trades table in session (already the latest analysis)
        st.session_state["trades_df"] = trades_df

        #: Set data simulation EV table
        #: (no row-wise apply: on an empty table it returns a DataFrame)
        data_simulation_ev_df["key"] = [
            f"{id_run_ev}-{ticker}"
            for id_run_ev, ticker in zip(
                data_simulation_ev_df["idRunEv"],
                data_simulation_ev_df["ticker"],
                strict=True,
            )
        ]
        key_to_get = {
            f"{id_run_ev}-{ticker}"
            for id_run_ev, ticker in zip(
                stock_analytics_df["idRunEv"], stock_analytics_df["Ticker"], strict=True
            )
            if pd.notna(id_run_ev) and pd.notna(ticker)
        }
        data_simulation_ev_df = data_simulation_ev_df.loc[
            data_simulation_ev_df["key"].isin(key_to_get)
        ].reset_index(drop=True)
        st.session_state["data_simulation_ev_df"] = data_simulation_ev_df

        st.session_state["update_front_end_df"] = False
    else:
        pass


def init_user_page():
    st.set_page_config(page_title="Home")
    st.header(f"Benvenuto {st.session_state.user_name}")
    if st.session_state.role != "admin":
        st.write(
            """Questa applicazione presenta i risultati del backtesting di alcune strategie di trading applicate a determinate azioni.
            \nCrea le tue liste di azioni preferite nella pagina **Watchlist** e aggiungi i titoli da **Cerca azioni** o da **Mercato**.
            \nPuoi aggiornare quando vuoi i segnali dei tuoi preferiti o ricalcolare i parametri delle strategie.
            """
        )
        st.write(
            "Se non vedi il pannello laterale clicca la freccia in alto a sinistra."
        )
    set_sidebar()


def set_input_period_backtesting_rsi_mfi():
    st.session_state["input_period_backtesting_rsi_mfi_temp"] = st.session_state[
        "input_period_backtesting_rsi_mfi"
    ]


def set_input_ticker_backtesting():
    st.session_state["input_ticker_backtesting_temp"] = st.session_state[
        "input_ticker_backtesting"
    ]


def set_input_ticker_backetesting_distribution():
    st.session_state["input_ticker_backtesting_distribution_temp"] = st.session_state[
        "input_ticker_backtesting_dist"
    ]


def set_sidebar():
    #: Set by app.py, missing when a page is opened from its URL
    for key in ("role", "user_id", "user_name"):
        st.session_state.setdefault(key, None)
    st.session_state["backtesting_run"] = False
    st.session_state["backtesting_ret_strategy_run"] = False
    init_session_dataframes()
    #: Show a navigation menu for authenticated
    with st.sidebar:
        st.page_link("pages/home_page.py", label="Home")
        st.page_link("pages/2_market.py", label="Mercato")
        if st.session_state.role not in ["user", "admin"]:
            st.page_link("pages/0_login.py", label="Login")
            st.page_link("pages/0_sign_up.py", label="Registrati")
        if st.session_state.role in ["user", "admin"]:
            st.divider()
            st.page_link("pages/1_search.py", label="Cerca azioni")
            st.page_link("pages/3_watchlist.py", label="Watchlist")
            st.page_link("pages/0_logout.py", label="Esci")
        st.divider()
        show_investment_alert_banner()


def show_create_list(user_id: int):
    db_gateway = DBGateway()
    with st.expander("Crea una nuova lista"):
        list_name_list = db_gateway.get_list(user_id=user_id)
        with st.form(key="create_list"):
            list_name = st.text_input(label="Nome lista", max_chars=30).strip()
            if st.form_submit_button("Crea"):
                if not list_name:
                    st.warning("Inserisci il nome della lista")
                elif list_name in list_name_list:
                    st.warning(
                        "Lista già creata, cambia il nome per creare una nuova lista"
                    )
                else:
                    db_gateway.create_list(
                        model=Lists, info=[{"userId": user_id, "listName": list_name}]
                    )
                    st.rerun()


def show_update_messages() -> None:
    """Messages of the last update: kept in session because the page reruns."""
    for message in st.session_state.pop("update_message_list", []):
        st.warning(message)


def _backtest_message_list(ticker: str, result_tuple: tuple) -> list[str]:
    """Strategies of ``backtest_all`` without a result (errors are caught there)."""
    fair_value_dict, *strategy_dict_list = result_tuple
    message_list = []
    #: A failed fair value has only the suggestions; indices never have one
    if "ticker" not in fair_value_dict and ticker not in EQUITY_INDEX:
        message_list.append(f"{ticker}: fair value non disponibile")
    message_list += [
        f"{ticker}: backtest {label} non riuscito"
        for label, strategy_dict in zip(
            ["RSI/MFI", "RET", "EW"], strategy_dict_list, strict=True
        )
        if not strategy_dict
    ]
    return message_list


def update_tickers(
    ticker_list: list[str], user_id: int, recompute: bool = False
) -> None:
    """Update the analyses of ``ticker_list`` and reload the session tables.

    By default the signals are updated with the saved parameters; with
    ``recompute``, or without saved parameters, the best ones are searched
    again. An error on a ticker doesn't stop the others.
    """
    message_list = []
    progress_obj = st.progress(0.0)
    for i, ticker in enumerate(ticker_list):
        progress_obj.progress(
            i / len(ticker_list),
            text=f"Aggiornamento di {ticker} ({i + 1}/{len(ticker_list)})",
        )
        try:
            if recompute or not has_saved_backtest(ticker):
                message_list += _backtest_message_list(
                    ticker, backtest_all(ticker=ticker, user_id=int(user_id))
                )
            else:
                update_all(
                    user_id=int(user_id),
                    ticker=ticker,
                    fair_value=ticker not in EQUITY_INDEX,
                    message_callback=message_list.append,
                )
        except Exception as e:  # noqa: BLE001  (e.g. unknown ticker, Yahoo down)
            print(f"Update of {ticker} failed: {e!r}")
            message_list.append(f"{ticker}: aggiornamento non riuscito")
    progress_obj.empty()
    st.session_state["update_message_list"] = message_list
    st.session_state["update_front_end_df"] = True


def show_update_buttons(ticker_list: list[str], user_id: int, key: str) -> None:
    signal_col, parameter_col = st.columns(2)
    with signal_col:
        update_signals = st.button(
            "Aggiorna segnali",
            key=f"update_signals_{key}",
            help="Usa i parametri di backtesting già salvati",
        )
    with parameter_col:
        recompute = st.button(
            "Ricalcola parametri",
            key=f"recompute_{key}",
            help="Ripete il backtesting e cerca i parametri migliori "
            "(alcuni secondi per titolo)",
        )
    if update_signals or recompute:
        update_tickers(ticker_list, user_id, recompute=recompute)
        st.rerun()


def show_analyse_button(user_id: int | None, ticker: str) -> None:
    """Let a registered user analyse a ticker that has no saved analysis."""
    show_update_messages()
    if user_id is None:
        st.write("Registrati per analizzare nuovi titoli")
    elif st.button("Analizza ora", key=f"analyse_{ticker}"):
        update_tickers([ticker], user_id)
        st.rerun()


def show_add_to_list(user_id: int, ticker: str, short_name: str) -> None:
    """Form to add ``ticker`` to the lists of the user where it is missing."""
    with get_db() as db_session:
        lists_df = get_table(
            db_session=db_session, model=Lists, filter_dict={"userId": user_id}
        )
        watchlist_df = get_table(
            db_session=db_session,
            model=Watchlist,
            filter_dict={"userId": user_id, "ticker": ticker},
        )
    if lists_df.empty:
        st.warning("Crea una lista per poter inserire l'azione al suo interno")
        show_create_list(user_id=user_id)
        return
    lists_df = lists_df.loc[~lists_df["id"].isin(watchlist_df["listId"])]
    if lists_df.empty:
        st.write("Azione già aggiunta in tutte le tue watchlist")
        return
    list_name_dict = dict(zip(lists_df["id"], lists_df["listName"], strict=True))
    with st.form(f"add_stock_in_list_{ticker}"):
        list_id = st.selectbox(
            label="Seleziona la lista in cui inserire l'azione",
            options=list(list_name_dict),
            format_func=list_name_dict.get,
        )
        submitted = st.form_submit_button("Aggiungi ai preferiti")
    if submitted:
        add_to_watchlist(
            user_id=user_id, list_id=int(list_id), ticker=ticker, short_name=short_name
        )
        #: First analysis, if nobody has requested it yet
        if not has_saved_backtest(ticker):
            update_tickers([ticker], user_id)
        st.switch_page("pages/3_watchlist.py")


def show_user_actions(user_id: int | None, ticker: str, short_name: str) -> None:
    """Bottom of the detail pages: update the analysis, add to the favourites."""
    if user_id is None:
        st.warning(
            "Registrandoti potrai aggiornare i risultati e aggiungere l'azione ai "
            "tuoi preferiti"
        )
        return
    show_update_messages()
    show_update_buttons([ticker], user_id, key=ticker)
    st.divider()
    show_add_to_list(user_id=int(user_id), ticker=ticker, short_name=short_name)


def show_investment_alert_banner():
    #: Set alert banner
    st.warning(
        "📌 **Nota Bene**: Questo sito è da considerarsi come un mero strumento di ricerca e sviluppo, e non intende in alcun modo costituire consulenza finanziaria, sollecitazione al pubblico risparmio o promuovere alcuna forma di investimento."
    )


def set_ticker_stock_page():
    #: The index form is not shown when there are no indices
    ticker = st.session_state.get("ticker_select_in_market_page") or (
        st.session_state.get("equity_ticker_select_in_market_page", "")
    )
    st.session_state["stock_detail"] = ticker.strip().upper() or None


def color_survived(val):
    if isinstance(val, str):
        color = "green" if "buy" in val else "red"
    else:
        color = "grey"
    return f"background-color: {color}"


def _pct(value: float) -> str:
    return f"{round(value * 100, 2)}%"


def show_returns_distribution(prices_df: pd.DataFrame) -> None:
    """Chart and text summary of the distribution of the returns."""
    distribution_obj = returns_distribution(prices_df["close"])
    st.pyplot(draw_returns_distribution(distribution_obj))
    st.write(f"- Volatilità giornaliera: {_pct(distribution_obj.daily.std)}")
    st.write(f"- Volatilità settimanale: {_pct(distribution_obj.weekly.std)}")
    st.write(f"- Volatilità mensile: {_pct(distribution_obj.monthly.std)}")
    st.write(f"- Volatilità annua: {_pct(distribution_obj.annual_volatility)}")
    st.write("")
    st.write(
        "Ipotizzando che la distribuzione dei rendimenti dell'azione sia una "
        "distribuzione normale, possiamo affermare che:"
    )
    for label, stats_obj in (
        ("giornaliero", distribution_obj.daily),
        ("settimanale", distribution_obj.weekly),
        ("mensile", distribution_obj.monthly),
    ):
        st.write(
            f"- Il rendimento {label} potrebbe oscillare tra il "
            f"{_pct(stats_obj.lower_90)} e il {_pct(stats_obj.upper_90)} "
            "con il 90% di probabilità"
        )
