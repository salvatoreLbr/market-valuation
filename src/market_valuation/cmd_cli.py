import traceback
from datetime import date, datetime

import pandas as pd

from market_valuation.company import Company
from market_valuation.config import SettingsClass
from market_valuation.db.crud import get_table
from market_valuation.db.gateway import DBGateway
from market_valuation.db.main import get_db
from market_valuation.db.models import (
    Lists,
    StocksSimulationElliottWaves,
    StocksSimulationRetDistribution,
    StocksSimulationRSIMFI,
    Watchlist,
)
from market_valuation.info_provider.get_info_yahoo import (
    CurrencyMissing,
    YahooQueryAdapter,
)
from market_valuation.instrument import Frequency
from market_valuation.progress import (
    MessageCallback,
    ProgressCallback,
    print_message,
)
from market_valuation.single_name.analysis_functions import (
    TechnicalAnalysis,
)
from market_valuation.single_name.backtest_engine import (
    TRANSACTION_COST_RATE,
    buy_hold_return,
)
from market_valuation.single_name.backtesting_strategy import (
    BackTesting,
    out_of_sample_record,
)
from market_valuation.single_name.elliot_waves import (
    compute_elliott_waves,
    compute_out_of_sample,
)
from market_valuation.single_name.utils import (
    compute_trades_and_performance,
    compute_trades_and_performance_distribution_analysis,
    unique_sessions,
)

CURRENCY_LIST = ["EUR", "USD", "JPY", "CNY", "GBP", "CHF", "SEK", "AUD", "CAD", "NZD"]


def has_saved_backtest(ticker: str) -> bool:
    """At least one strategy of ``ticker`` has saved parameters to reuse."""
    data_gateway = DBGateway()
    return any(
        not data_gateway.get_latest_by_ticker(model, ticker).empty
        for model in (
            StocksSimulationRSIMFI,
            StocksSimulationRetDistribution,
            StocksSimulationElliottWaves,
        )
    )


def add_to_watchlist(user_id: int, list_id: int, ticker: str, short_name: str) -> bool:
    """Add ``ticker`` to a list of the user; False if it is already there."""
    with get_db() as db_session:
        list_df = get_table(
            db_session=db_session,
            model=Lists,
            filter_dict={"id": list_id, "userId": user_id},
        )
        watchlist_df = get_table(
            db_session=db_session,
            model=Watchlist,
            filter_dict={"userId": user_id, "listId": list_id, "ticker": ticker},
        )
    if list_df.empty:
        raise ValueError(f"List {list_id} does not belong to user {user_id}")
    if not watchlist_df.empty:
        return False
    DBGateway().create_watchlist(
        model=Watchlist,
        info=[
            {
                "userId": user_id,
                "listId": list_id,
                "ticker": ticker,
                "shortName": short_name,
            }
        ],
    )
    return True


def backtest_all(ticker: str, period: str | None = "max", user_id: int | None = None):
    """Fair value and full parameter search of every strategy."""
    #: Download the price history once and share it among the strategies
    prices_df = Company(
        gateway=YahooQueryAdapter(), ticker=ticker
    ).get_historical_prices(period=period)
    fair_value_res_dict = compute_fair_value(ticker=ticker, user_id=user_id)
    rsi_mfi_res_dict = backtesting_rsi_mfi(
        ticker=ticker, period=period, user_id=user_id, prices_df=prices_df
    )
    ret_res_dict = backtesting_ret(
        ticker=ticker, period=period, user_id=user_id, prices_df=prices_df
    )
    elliott_waves_dict = backtesting_elliott_waves(
        ticker=ticker, period=period, user_id=user_id, prices_df=prices_df
    )
    return (
        fair_value_res_dict,
        rsi_mfi_res_dict,
        ret_res_dict,
        elliott_waves_dict,
    )


def _saved_oos_start_date(strategy_df: pd.DataFrame) -> date | None:
    """Start of the out-of-sample of saved parameters.

    None for the analyses saved without it: their parameters were chosen on
    the whole history, so nothing is out of sample.
    """
    value = strategy_df["oosStartDate"].values[0]
    return None if pd.isna(value) else pd.Timestamp(value).date()


def backtesting_elliott_waves(
    ticker: str,
    period: str | None = "max",
    user_id: int | None = None,
    prices_df: pd.DataFrame | None = None,
    progress_callback: ProgressCallback | None = None,
    message_callback: MessageCallback = print_message,
):
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway, ticker=ticker)
    data_gateway = DBGateway()
    try:
        strategy_dict = BackTesting(
            company=company_obj,
            data_gateway=data_gateway,
            period=period,
            user_id=user_id,
            prices_df=prices_df,
            progress_callback=progress_callback,
            message_callback=message_callback,
        ).backtesting_elliott_waves_strategy()

        print(f"*** Result backtesting Elliott Waves on {ticker} ***")
        for key, value in strategy_dict.items():
            print(f"{key}: {value}")

        return strategy_dict
    except Exception as e:
        error_text = "Backtesting of Elliott Waves for stock {} - not computed for the following error: {} - Traceback: {}".format(
            ticker, e.args, "".join(traceback.format_tb(e.__traceback__))
        )
        message_callback(error_text)

        return {}


def backtesting_ret(
    ticker: str,
    period: str | None = "max",
    user_id: int | None = None,
    prices_df: pd.DataFrame | None = None,
    progress_callback: ProgressCallback | None = None,
    message_callback: MessageCallback = print_message,
) -> dict:
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway, ticker=ticker)
    data_gateway = DBGateway()
    try:
        strategy_dict = BackTesting(
            company=company_obj,
            data_gateway=data_gateway,
            period=period,
            user_id=user_id,
            prices_df=prices_df,
            progress_callback=progress_callback,
            message_callback=message_callback,
        ).backtesting_distribution_ret_strategy()
        #: Loop for printing RSI/MFI performance
        for key, item in strategy_dict.items():
            if key in SettingsClass.ret_dist_info_to_print.keys():
                if key in SettingsClass.percentage_value:
                    item = str(round(item * 100, 2)) + "%"
                print(f"##--- {key}: {item}")

        return strategy_dict

    except Exception as e:
        error_text = "Backtesting RET for stock {} - not computed for the following error: {} - Traceback: {}".format(
            ticker, e.args, "".join(traceback.format_tb(e.__traceback__))
        )
        message_callback(error_text)

        return {}


def backtesting_rsi_mfi(
    ticker: str,
    period: str | None = "max",
    user_id: int | None = None,
    prices_df: pd.DataFrame | None = None,
    progress_callback: ProgressCallback | None = None,
    message_callback: MessageCallback = print_message,
) -> dict:
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway, ticker=ticker)
    data_gateway = DBGateway()
    try:
        strategy_dict = BackTesting(
            company=company_obj,
            data_gateway=data_gateway,
            period=period,
            user_id=user_id,
            prices_df=prices_df,
            progress_callback=progress_callback,
            message_callback=message_callback,
        ).backtesting_rsi_mfi_strategy()
        #: Loop for printing RSI/MFI performance
        for key, item in strategy_dict.items():
            if key in SettingsClass.rsi_mfi_info_to_print.keys():
                if key in SettingsClass.percentage_value:
                    item = str(round(item * 100, 2)) + "%"
                print(f"##--- {key}: {item}")
        print("##################################################################")
        print(
            "RSI at",
            strategy_dict["days_rsi"],
            " Suggestion:",
            strategy_dict["suggestion_rsi"],
        )
        print(
            "MFI at",
            strategy_dict["days_mfi"],
            " Suggestion:",
            strategy_dict["suggestion_mfi"],
        )
        print("##################################################################")

        return strategy_dict
    except Exception as e:
        error_text = "Backtesting RSI-MFI for stock {} - not computed for the following error: {} - Traceback: {}".format(
            ticker, e.args, "".join(traceback.format_tb(e.__traceback__))
        )
        message_callback(error_text)

        return {}


def compute_fair_value(
    ticker: str,
    user_id: int | None = None,
    print_results: bool | None = True,
) -> dict:
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway, ticker=ticker)
    data_gateway = DBGateway()

    for i, currency in enumerate(CURRENCY_LIST):
        try:
            strategy_dict = BackTesting(
                company=company_obj, data_gateway=data_gateway, user_id=user_id
            ).compute_simulated_ev(currency=currency)
            break
        except CurrencyMissing:
            if i + 1 < len(CURRENCY_LIST):
                print(
                    f"No data with currency equals to {currency}, trying to compute with {CURRENCY_LIST[i + 1]}.."
                )
                continue
            else:
                print("No balance sheet available with every possible currency")
                strategy_dict = {
                    "strategyFromEV": "no-trade",
                    "strategyFromPe": "no-trade",
                }
                break
        except Exception as e:
            text = "- Simulation EV not computed for ticker {} for the following error: {} - Traceback: {}".format(
                ticker, e.args, "".join(traceback.format_tb(e.__traceback__))
            )
            print(text)
            strategy_dict = {"strategyFromEV": "no-trade", "strategyFromPe": "no-trade"}

    #: Show results
    if print_results:
        for key, item in strategy_dict.items():
            if key in SettingsClass.ev_info_to_print.keys():
                print(f"##--- {SettingsClass.ev_info_to_print[key]}: {item}")

    return strategy_dict


def main_backtesting_rsi_mfi(
    ticker: str,
    period: str | None = "max",
    user_id: int | None = None,
) -> dict:
    return backtesting_rsi_mfi(ticker, period, user_id)


def update_fair_value(user_id: int, ticker: str):
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway, ticker=ticker)
    data_gateway = DBGateway()
    for i, currency in enumerate(CURRENCY_LIST):
        try:
            BackTesting(
                company=company_obj,
                data_gateway=data_gateway,
                user_id=int(user_id),
            ).compute_simulated_ev(currency=currency)
            break
        except CurrencyMissing:
            if i + 1 < len(CURRENCY_LIST):
                print(
                    f"No data with currency equals to {currency}, trying to compute with {CURRENCY_LIST[i + 1]}.. .."
                )
                continue
            else:
                print("No balance sheet available with every possible currency")
                break
        except Exception as e:
            text = "- Simulation EV not computed for ticker {} for the following error: {} - Traceback: {}".format(
                ticker, e.args, "".join(traceback.format_tb(e.__traceback__))
            )
            print(text)


def update_ew_strategy(
    ew_strategy_df: pd.DataFrame,
    historic_prices_df: pd.DataFrame,
    user_id: int,
    ticker: str,
    short_name: str,
):
    window_peak_through = int(ew_strategy_df.window_peak_through.values[0])
    perc_end_of_target_wave_2 = ew_strategy_df.percEndOfTargetWave2.values[0]
    perc_end_of_target_wave_4 = ew_strategy_df.percEndOfTargetWave4.values[0]
    horizon_distr = ew_strategy_df.horizonDistribution.values[0]
    combination = [
        window_peak_through,
        perc_end_of_target_wave_2,
        perc_end_of_target_wave_4,
        horizon_distr,
    ]
    results_df, trade_info_list = compute_elliott_waves(
        ticker=ticker, prices_df=historic_prices_df, combinations=combination
    )
    oos_start_date = _saved_oos_start_date(ew_strategy_df)
    out_of_sample_obj = (
        compute_out_of_sample(historic_prices_df, combination, oos_start_date)
        if oos_start_date is not None
        else None
    )

    #: Save results in db
    analysis_date = datetime.today()
    first_price = historic_prices_df.loc[historic_prices_df.index[0], "high"]
    first_date = historic_prices_df.loc[historic_prices_df.index[0], "date"]
    last_price = historic_prices_df.loc[historic_prices_df.index[-1], "low"]
    last_date = historic_prices_df.loc[historic_prices_df.index[-1], "date"]
    if isinstance(last_date, datetime):
        last_date = last_date.date()
    if isinstance(first_date, datetime):
        first_date = first_date.date()
    ret_buy_hold = buy_hold_return(
        historic_prices_df["high"].to_numpy(float),
        historic_prices_df["low"].to_numpy(float),
        TRANSACTION_COST_RATE,
    )
    n_days_series = (last_date - first_date).days
    strategy_dict = {
        "userId": user_id,
        "ticker": ticker,
        "shortName": short_name,
        "analysisDate": analysis_date,
        "firstDatePrice": first_date,
        "firstPrice": first_price,
        "lastDatePrice": last_date,
        "lastPrice": last_price,
        "interval": "1d",
        "period": "max",
        "nDays": n_days_series,
        "retBuyHold": ret_buy_hold,
        "window_peak_through": window_peak_through,
        "percEndOfTargetWave2": perc_end_of_target_wave_2,
        "percEndOfTargetWave3": None,
        "percEndOfTargetWave4": perc_end_of_target_wave_4,
        "percEndOfTargetWave5": None,
        "horizonDistribution": horizon_distr,
        "maxStrategyRetEW": results_df.iloc[0]["ret_strategy"],
        "suggestionEW": results_df.iloc[0]["suggestion_ew"],
        "lastDateTradeEW": results_df.iloc[0]["last_trade_date_ew"],
        "nTradeEW": int(results_df.iloc[0]["n_trade"]),
        "meanRetEW": results_df.iloc[0]["mean_ret_ew"],
        "meanDaysEW": results_df.iloc[0]["mean_days_ew"],
        **out_of_sample_record({"EW": out_of_sample_obj}, oos_start_date),
    }
    data_gateway = DBGateway()
    data_gateway.save_strategy_elliott_waves(strategy_dict)

    #: Save trades info in db
    trade_df = pd.DataFrame(
        trade_info_list, columns=["tradeDate", "trade", "tradePrice"]
    )
    trade_df["indicator"] = "EW"
    trade_df["analysisDate"] = analysis_date
    trade_df["ticker"] = ticker
    trade_df["shortName"] = short_name
    trade_list_dict = trade_df.to_dict("records")
    DBGateway().save_trades_list(trade_list_dict)


def update_ret_strategy(
    stock_ret_dist_df: pd.DataFrame,
    historic_prices_df: pd.DataFrame,
    ticker: str,
):
    #: Get parameters for run
    short_name = stock_ret_dist_df.shortName.values[0]
    buy_Level_RET = stock_ret_dist_df.buyLevel.values[0]
    buy_Frequency_RET = stock_ret_dist_df.buyFrequency.values[0]
    sell_Level_RET = stock_ret_dist_df.sellLevel.values[0]
    sell_Frequency_RET = stock_ret_dist_df.sellFrequency.values[0]
    params = [
        (buy_Level_RET, Frequency[buy_Frequency_RET]),
        (sell_Level_RET, Frequency[sell_Frequency_RET]),
    ]
    #: Compute strategy
    data_gateway = DBGateway()
    oos_start_date = _saved_oos_start_date(stock_ret_dist_df)
    performance_obj = compute_trades_and_performance_distribution_analysis(
        prices_analysis=historic_prices_df,
        params=params,
        oos_start_date=oos_start_date,
    )
    trade_list = performance_obj.trade_list
    n_trades = performance_obj.n_trades
    last_trade_type = performance_obj.last_trade_type
    last_trade_date = performance_obj.last_trade_date
    last_trade_price = performance_obj.last_trade_price
    if last_trade_price is not None:
        last_trade_price = round(last_trade_price, 2)
    ret_strategy = performance_obj.ret_strategy
    #: Update infos about distribution strategy
    trade_df = pd.DataFrame(trade_list, columns=["tradeDate", "trade", "tradePrice"])
    trade_df["indicator"] = "RET"
    analysis_date = datetime.today()
    trade_df["analysisDate"] = analysis_date
    trade_df["ticker"] = ticker
    trade_df["shortName"] = short_name
    trade_list_dict = trade_df.to_dict("records")
    DBGateway().save_trades_list(trade_list_dict)
    strategy_dict = {
        "ticker": ticker,
        "shortName": short_name,
        "analysisDate": analysis_date,
        "buyLevel": buy_Level_RET,
        "buyFrequency": buy_Frequency_RET,
        "sellLevel": sell_Level_RET,
        "sellFrequency": sell_Frequency_RET,
        "retStrategy": ret_strategy,
        "nTrades": int(n_trades),
        "suggestion": last_trade_type,
        "lastTradeDate": last_trade_date,
        "lastTradePrice": last_trade_price,
        **out_of_sample_record({"RET": performance_obj.out_of_sample}, oos_start_date),
    }
    data_gateway.save_strategy_ret_dist(strategy_dict)


def update_rsi_mfi_strategy(
    stock_info_df: pd.DataFrame,
    historic_prices_df: pd.DataFrame,
    user_id: int,
    ticker: str,
    stock_name: str,
):
    data_gateway = DBGateway()

    oos_start_date = _saved_oos_start_date(stock_info_df)
    #: Calcola MFI
    days_mfi = int(stock_info_df["daysMFI"].values[0])
    buy_level_mfi = int(stock_info_df["buyLevelMFI"].values[0])
    sell_level_mfi = int(stock_info_df["sellLevelMFI"].values[0])
    #: Compute mfi series for best strategy
    mfi_results_df = TechnicalAnalysis(historic_prices_df).compute_mfi(days_mfi)
    performance_obj = compute_trades_and_performance(
        prices_analysis=historic_prices_df,
        mfi_rsi_results_df=mfi_results_df,
        buy_level=buy_level_mfi,
        sell_level=sell_level_mfi,
        oos_start_date=oos_start_date,
    )
    oos_mfi_obj = performance_obj.out_of_sample
    trade_mfi_list = performance_obj.trade_list
    n_trade_mfi = performance_obj.n_trade
    last_mfi = performance_obj.last_value
    last_trade_date_mfi = performance_obj.last_trade_date
    suggestion_mfi = performance_obj.suggestion
    mean_ret_mfi = performance_obj.mean_ret
    mean_days_mfi = performance_obj.mean_days
    ret_mfi_strategy = performance_obj.ret_strategy
    #: Calcola RSI
    days_rsi = int(stock_info_df["daysRSI"].values[0])
    buy_level_rsi = int(stock_info_df["buyLevelRSI"].values[0])
    sell_level_rsi = int(stock_info_df["sellLevelRSI"].values[0])
    #: Compute rsi series for best strategy
    rsi_results_df = TechnicalAnalysis(historic_prices_df).compute_rsi(days_rsi)
    performance_obj = compute_trades_and_performance(
        prices_analysis=historic_prices_df,
        mfi_rsi_results_df=rsi_results_df,
        buy_level=buy_level_rsi,
        sell_level=sell_level_rsi,
        oos_start_date=oos_start_date,
    )
    oos_rsi_obj = performance_obj.out_of_sample
    trade_rsi_list = performance_obj.trade_list
    n_trade_rsi = performance_obj.n_trade
    last_rsi = performance_obj.last_value
    last_trade_date_rsi = performance_obj.last_trade_date
    suggestion_rsi = performance_obj.suggestion
    mean_ret_rsi = performance_obj.mean_ret
    mean_days_rsi = performance_obj.mean_days
    ret_rsi_strategy = performance_obj.ret_strategy

    #: Save infos in tables
    analysis_date = datetime.today()
    first_price = historic_prices_df.loc[historic_prices_df.index[0], "high"]
    first_date = historic_prices_df.loc[historic_prices_df.index[0], "date"]
    last_price = historic_prices_df.loc[historic_prices_df.index[-1], "low"]
    last_date = historic_prices_df.loc[historic_prices_df.index[-1], "date"]
    if isinstance(last_date, datetime):
        last_date = last_date.date()
    if isinstance(first_date, datetime):
        first_date = first_date.date()
    ret_buy_hold = buy_hold_return(
        historic_prices_df["high"].to_numpy(float),
        historic_prices_df["low"].to_numpy(float),
        TRANSACTION_COST_RATE,
    )
    n_days_series = (last_date - first_date).days
    strategy_dict = {
        "userId": user_id,
        "ticker": ticker,
        "shortName": stock_name,
        "analysisDate": analysis_date,
        "firstDatePrice": first_date,
        "firstPrice": first_price,
        "lastDatePrice": last_date,
        "lastPrice": last_price,
        "interval": "1d",
        "period": "max",
        "retBuyHold": ret_buy_hold,
        "nDays": float(n_days_series),
        "daysRSI": days_rsi,
        "buyLevelRSI": buy_level_rsi,
        "sellLevelRSI": sell_level_rsi,
        "maxStrategyRetRSI": ret_rsi_strategy,
        "lastRSI": last_rsi,
        "suggestionRSI": suggestion_rsi,
        "lastDateTradeRSI": last_trade_date_rsi,
        "nTradeRSI": n_trade_rsi,
        "meanRetRSI": mean_ret_rsi,
        "meanDaysRSI": int(mean_days_rsi),
        "daysMFI": days_mfi,
        "buyLevelMFI": buy_level_mfi,
        "sellLevelMFI": sell_level_mfi,
        "maxStrategyRetMFI": ret_mfi_strategy,
        "lastMFI": last_mfi,
        "suggestionMFI": suggestion_mfi,
        "lastDateTradeMFI": last_trade_date_mfi,
        "nTradeMFI": n_trade_mfi,
        "meanRetMFI": mean_ret_mfi,
        "meanDaysMFI": int(mean_days_mfi),
        **out_of_sample_record(
            {"RSI": oos_rsi_obj, "MFI": oos_mfi_obj}, oos_start_date
        ),
    }
    #: Save strategy info output
    data_gateway.save_strategy_rsi_mfi_info(strategy_dict)
    #: Save trades in Trades table
    trade_rsi_df = pd.DataFrame(
        trade_rsi_list, columns=["tradeDate", "trade", "tradePrice"]
    )
    trade_rsi_df["indicator"] = "RSI"
    trade_mfi_df = pd.DataFrame(
        trade_mfi_list, columns=["tradeDate", "trade", "tradePrice"]
    )
    trade_mfi_df["indicator"] = "MFI"
    trade_df = pd.concat([trade_rsi_df, trade_mfi_df], axis=0).reset_index(drop=True)
    trade_df["analysisDate"] = analysis_date
    trade_df["ticker"] = ticker
    trade_df["shortName"] = stock_name
    trade_list_dict = trade_df.to_dict("records")
    DBGateway().save_trades_list(trade_list_dict)


def update_all(
    user_id: int,
    ticker: str,
    fair_value: bool | None = True,
    message_callback: MessageCallback = print_message,
):
    """Recompute the saved strategies of ``ticker`` on the latest prices.

    Messages for the user (e.g. no data from Yahoo) go to ``message_callback``.
    """
    data_gateway = DBGateway()
    ##############
    #: Update EV #
    ##############
    if fair_value:
        update_fair_value(user_id=user_id, ticker=ticker)

    #: Get historic prices
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    ticker_info_df = company_obj.find_ticker(company=company_obj.ticker)
    if ticker_info_df.shape[0] > 0:
        short_name = ticker_info_df.loc[0, "shortname"]
        historic_prices_df = unique_sessions(
            company_obj.get_historical_prices(ticker=ticker, period="max")
        )

        #####################
        #: Update RSI - MFI #
        #####################
        #: Get info to pass to update_rsi_mfi_strategy
        #: Latest analysis for this ticker (computed by the database)
        simulation_rsi_mfi_df = data_gateway.get_latest_by_ticker(
            StocksSimulationRSIMFI, ticker
        )
        if simulation_rsi_mfi_df.shape[0] > 0:
            #: Update EV - rsi mfi strategy
            update_rsi_mfi_strategy(
                stock_info_df=simulation_rsi_mfi_df,
                historic_prices_df=historic_prices_df,
                user_id=user_id,
                ticker=ticker,
                stock_name=short_name,
            )
        else:
            message_callback(
                f"- Nessuna informazione di backtesting RSI e MFI per {ticker}"
            )

        ##############################
        #: Update RET distr strategy #
        ##############################
        #: Latest analysis for this ticker (computed by the database)
        stock_ret_dist_df = data_gateway.get_latest_by_ticker(
            StocksSimulationRetDistribution, ticker
        )
        if stock_ret_dist_df.shape[0] > 0:
            update_ret_strategy(
                stock_ret_dist_df=stock_ret_dist_df,
                historic_prices_df=historic_prices_df,
                ticker=ticker,
            )
        else:
            message_callback(f"- Nessuna informazione di backtesting RET per {ticker}")

        ##################################
        #: Update Elliott Waves strategy #
        ##################################
        #: Latest analysis for this ticker (computed by the database)
        stock_ew_df = data_gateway.get_latest_by_ticker(
            StocksSimulationElliottWaves, ticker
        )
        if stock_ew_df.shape[0] > 0:
            update_ew_strategy(
                ew_strategy_df=stock_ew_df,
                historic_prices_df=historic_prices_df,
                user_id=user_id,
                ticker=ticker,
                short_name=short_name,
            )
        else:
            message_callback(
                f"- Nessuna informazione di backtesting Elliott Waves per {ticker}"
            )
    else:
        message_callback(f"Nessuna risposta ricevuta da Yahoo per il ticker: {ticker}")
