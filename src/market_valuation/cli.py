import os
from datetime import datetime
from pathlib import Path

import click
import pandas as pd

from market_valuation.chart import draw_stock_price_chart
from market_valuation.cmd_cli import (
    backtest_all,
    backtesting_elliott_waves,
    backtesting_ret,
    backtesting_rsi_mfi,
    compute_fair_value,
    update_all,
)
from market_valuation.company import Company
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter
from market_valuation.instrument import Frequency
from market_valuation.single_name.analysis_functions import (
    TechnicalAnalysis,
    compute_ret,
)
from market_valuation.single_name.backtest_engine import (
    TRANSACTION_COST_RATE,
    buy_hold_return,
)
from market_valuation.single_name.elliot_waves import compute_elliott_waves
from market_valuation.single_name.utils import compute_trades_and_performance


def _save_trades_chart(
    prices_df: pd.DataFrame, trade_list: list, prefix: str, ticker: str
) -> Path:
    """Save the price chart with the trades in ./output and return its path."""
    trade_df = pd.DataFrame(
        trade_list, columns=["date_trade", "type_trade", "price_trade"]
    )
    fig = draw_stock_price_chart(price_df=prices_df, trade_df=trade_df)
    chart_dir = Path(os.getcwd()).joinpath("output")
    chart_dir.mkdir(exist_ok=True)
    chart_path = chart_dir.joinpath(
        f"{prefix}_chart_{ticker}_{datetime.today().strftime('%Y%m%d%H%M%S')}.png"
    )
    fig.savefig(chart_path)
    print(f"** Chart saved at {chart_path}")
    return chart_path


@click.group(name="company")
def company():
    """CLI of market-valuation (console script ``company``).

    Only argument parsing and printing: the computations are in
    ``cmd_cli`` (service layer shared with the webapp and the batch) and
    in ``single_name``.
    """


@company.command("find_ticker")
@click.argument("company", type=click.STRING)
@click.argument("country", type=click.STRING, required=False)
def find_ticker(company: str, country: str | None = None):
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)
    data_df = company_obj.find_ticker(company, country)
    pd.set_option("display.max_columns", None)
    print(data_df)


@company.command("get_info")
@click.argument("ticker", type=click.STRING)
def get_info(
    ticker: str,
):
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)
    info_dict = company_obj.get_info(ticker)
    for key, item in info_dict.__dict__.items():
        if key in ["enterpriseValue", "floatShares", "sharesOutstanding"]:
            print(f"#-- {key}: {round(item, 2)} Mln")
        else:
            print(f"#-- {key}: {item}")


@company.command("get_balance_sheet")
@click.argument("ticker", type=click.STRING)
@click.option("--detail/--no-detail", default=True)
@click.option(
    "--currency",
    type=click.Choice(["EUR", "USD"]),
    default="EUR",
    show_default=True,
)
def get_balance_sheet(ticker: str, detail: bool, currency: str):
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)
    balance_sheet_list = company_obj.get_balance_sheet(ticker=ticker, currency=currency)
    year_list = sorted([bs.year for bs in balance_sheet_list])
    for year in year_list:
        print(f"#-- Data for year: {year}")
        balance_sheet_obj = [bs for bs in balance_sheet_list if bs.year == year][0]
        for key, item in balance_sheet_obj.__dict__.items():
            if key not in ["year", "month"]:
                if key in ["assets", "liabilities"]:
                    if detail:
                        if key == "assets":
                            print(
                                f"##--- Inventories: {round(item.get_inventories(), 2)}"
                            )
                            print(
                                f"##--- Current assets: {round(item.get_current_assets(), 2)}"
                            )
                            print(
                                f"##--- Long term assets: {round(item.get_long_term_assets(), 2)}"
                            )
                            print(
                                f"##--- Intangible assets: {round(item.get_intangible_assets(), 2)}"
                            )
                            print(
                                f"##--- Tangible assets: {round(item.get_tangible_assets(), 2)}"
                            )
                        else:
                            print(
                                f"##--- Current liabilities: {round(item.get_current_liabilities(), 2)}"
                            )
                            print(
                                f"##--- Long term debt: {round(item.get_long_term_debt(), 2)}"
                            )
                            print(f"##--- Equity: {round(item.get_equity(), 2)}")
                    else:
                        for key_sub, item_sub in item.__dict__.items():
                            print(f"##--- {key_sub}: {item_sub}")
                else:
                    print(f"##--- {key}: {item}")
        print("\n")


@company.command("get_income_statement")
@click.argument("ticker", type=click.STRING)
@click.option("--detail/--no-detail", default=True)
@click.option(
    "--currency",
    type=click.Choice(["EUR", "USD"]),
    default="EUR",
    show_default=True,
)
def get_income_statement(ticker: str, detail: bool, currency: str):
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)
    income_statement_list = company_obj.get_income_statement(
        ticker=ticker, currency=currency
    )
    year_list = sorted([bs.year for bs in income_statement_list])
    for year in year_list:
        print(f"#-- Data for year: {year}")
        income_stmt_obj = [bs for bs in income_statement_list if bs.year == year][0]
        for key, item in income_stmt_obj.__dict__.items():
            if key not in ["year", "month"]:
                if key in ["costs", "revenues"]:
                    if detail:
                        for key_sub, item_sub in item.__dict__.items():
                            if key_sub not in ["year", "month"]:
                                print(f"##--- {key_sub}: {item_sub}")
                else:
                    print(f"##--- {key}: {item}")
        print("\n")


@company.command("get_cashflow")
@click.argument("ticker", type=click.STRING)
@click.option(
    "--currency",
    type=click.Choice(["EUR", "USD"]),
    default="EUR",
    show_default=True,
)
def get_cash_flow(ticker: str, currency: str):
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)
    cash_flow_list = company_obj.get_cash_flow(ticker=ticker, currency=currency)
    year_list = sorted([bs.year for bs in cash_flow_list])
    for year in year_list:
        print(f"#-- Data for year: {year}")
        cash_flow_obj = [bs for bs in cash_flow_list if bs.year == year][0]
        for key, item in cash_flow_obj.__dict__.items():
            if key not in ["year", "month"]:
                print(f"##--- {key}: {item}")
        print("\n")


@company.command("fair_value")
@click.argument("ticker", type=click.STRING)
def cli_cmd_compute_fair_value(
    ticker: str,
):
    compute_fair_value(ticker)


@company.command("backtest")
@click.argument("ticker", type=click.STRING)
@click.option(
    "--indicator",
    type=click.Choice(["rsi-mfi", "ret", "elliott-waves"]),
    default="rsi-mfi",
    show_default=True,
)
def cli_cmd_backtest(ticker: str, indicator: str):
    if indicator == "elliott-waves":
        backtesting_elliott_waves(ticker=ticker)
    elif indicator == "ret":
        backtesting_ret(ticker=ticker)
    elif indicator == "rsi-mfi":
        backtesting_rsi_mfi(ticker=ticker)


@company.command("backtest_all")
@click.argument("ticker", type=click.STRING)
def cli_cmd_backtest_all(
    ticker: str,
):
    backtest_all(ticker)


@company.command("elliott_waves")
@click.option(
    "--horizon-distr",
    type=click.Choice(["daily", "weekly", "monthly", "yearly"]),
    default="daily",
    show_default=True,
)
@click.argument("ticker", type=click.STRING)
@click.argument("window_peak_through", type=click.INT, required=False, default=5)
@click.argument(
    "perc_end_of_target_wave_2", type=click.FLOAT, required=False, default=0.5
)
@click.argument(
    "perc_end_of_target_wave_4", type=click.FLOAT, required=False, default=0.5
)
def cli_compute_elliott_waves(
    horizon_distr: str,
    ticker: str,
    window_peak_through: int,
    perc_end_of_target_wave_2: float,
    perc_end_of_target_wave_4: float,
):
    """Elliott waves on TICKER: buy at the end of wave 2 / 4 if the
    probability of reaching the wave 3 / 5 target is at least
    PERC_END_OF_TARGET_WAVE_2 / _4."""
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    prices_df = company_obj.get_historical_prices(
        ticker=ticker, period="max", interval="1d"
    )
    combination = [
        window_peak_through,
        perc_end_of_target_wave_2,
        perc_end_of_target_wave_4,
        horizon_distr,
    ]
    results_df, trade_info_list = compute_elliott_waves(
        ticker=ticker, prices_df=prices_df, combinations=combination
    )
    ret_buy_hold = round(results_df["ret_buy_hold"].values[0] * 100, 2)
    ret_strategy = round(results_df["ret_strategy"].values[0] * 100, 2)
    n_trades = int(results_df["n_trade"].values[0])
    last_trade_date = results_df["last_trade_date_ew"].values[0]
    last_trade_type = results_df["suggestion_ew"].values[0]
    last_trade_price = round(trade_info_list[-1][2]) if len(trade_info_list) > 0 else 0

    print("##################################################################")
    print(f"### Results Elliott Waves for {ticker}")
    print(f"#- window_peak_through: {window_peak_through}")
    print(f"#- perc_end_of_target_wave_2: {perc_end_of_target_wave_2}")
    print(f"#- perc_end_of_target_wave_4: {perc_end_of_target_wave_4}")
    print(f"#- horizon_distr: {horizon_distr}")
    print(f"#- ret_buy_hold: {ret_buy_hold}%")
    print(f"#- ret_strategy: {ret_strategy}%")
    print(f"#- n_trades: {n_trades}")
    print(f"#- last_trade_date: {last_trade_date}")
    print(f"#- last_trade_type: {last_trade_type}")
    print(f"#- last_trade_price: {last_trade_price}")

    _save_trades_chart(
        prices_df, trade_info_list, prefix="elliott_waves", ticker=ticker
    )


@company.command("rsi_mfi")
@click.option(
    "--indicator",
    type=click.Choice(["rsi", "mfi"]),
    default="rsi",
    show_default=True,
)
@click.argument("ticker", type=click.STRING)
@click.argument("days", type=click.INT)
@click.argument("buy_level", type=click.FLOAT)
@click.argument("sell_level", type=click.FLOAT)
@click.argument("period", type=click.STRING, required=False, default="max")
@click.argument("interval", type=click.STRING, required=False, default="1d")
def cli_compute_rsi_mfi_indicator(
    ticker: str,
    days: int,
    buy_level: float,
    sell_level: float,
    indicator: str,
    period: str | None = "max",
    interval: str | None = "1d",
):
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    price_df = company_obj.get_historical_prices(
        ticker=ticker, period=period, interval=interval
    )
    engine_tech_analysis = TechnicalAnalysis(price=price_df)
    if indicator == "rsi":
        indicator_results_df = engine_tech_analysis.compute_rsi(days)
    elif indicator == "mfi":
        indicator_results_df = engine_tech_analysis.compute_mfi(days)
    else:
        raise Exception("!!! indicator name not valid !!!")

    performance_obj = compute_trades_and_performance(
        prices_analysis=price_df,
        mfi_rsi_results_df=indicator_results_df,
        buy_level=buy_level,
        sell_level=sell_level,
    )
    trade_info_list = performance_obj.trade_list
    #: Buy & hold on the sample where the indicator is available
    sample_df = price_df.join(indicator_results_df).dropna()
    if sample_df.empty:
        print(
            f"!!! Not enough prices for {indicator} over {days} days "
            f"({len(price_df)} rows available)"
        )
        return
    ret_buy_hold = buy_hold_return(
        sample_df["high"].to_numpy(float),
        sample_df["low"].to_numpy(float),
        TRANSACTION_COST_RATE,
    )
    print("##################################################################")
    print(f"### Results for {indicator} indicator")
    print(f"#- days: {days}")
    print(f"#- buy_level: {buy_level}")
    print(f"#- sell_level: {sell_level}")
    print(f"#- ret_buy_hold: {ret_buy_hold}")
    print(f"#- ret_strategy: {performance_obj.ret_strategy}")
    print(f"#- n_trades: {performance_obj.n_trade}")
    print(f"#- last trade date: {performance_obj.last_trade_date}")
    print(f"#- indicator value today: {round(performance_obj.last_value, 2)}")
    print(f"#- suggestion today: {performance_obj.suggestion}")
    print("#- last 10 days with indicator value")
    pd.set_option("display.max_columns", None)
    print(sample_df.iloc[-10:])

    _save_trades_chart(price_df, trade_info_list, prefix=indicator, ticker=ticker)


@company.command("ret")
@click.option(
    "--buy-frequency",
    type=click.Choice(
        ["ANNUALE", "TRIMESTRALE", "MENSILE", "SETTIMANALE", "GIORNALIERA"]
    ),
    required=True,
)
@click.option(
    "--sell-frequency",
    type=click.Choice(
        ["ANNUALE", "TRIMESTRALE", "MENSILE", "SETTIMANALE", "GIORNALIERA"]
    ),
    required=True,
)
@click.argument("ticker", type=click.STRING, required=True)
@click.argument("buy_level", type=click.FLOAT, required=True)
@click.argument("sell_level", type=click.FLOAT, required=True)
def cli_compute_ret_indicator(
    buy_frequency: str,
    sell_frequency: str,
    ticker: str,
    buy_level: float,
    sell_level: float,
):
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    prices_df = company_obj.get_historical_prices(
        ticker=ticker, period="max", interval="1d"
    )
    #: Convert string frequency to Frequency obj
    buy_frequency_obj = Frequency.from_string(buy_frequency)
    sell_frequency_obj = Frequency.from_string(sell_frequency)
    results_df, trade_info_list = compute_ret(
        prices=prices_df,
        params=[(buy_level, buy_frequency_obj), (sell_level, sell_frequency_obj)],
    )
    ret_buy_hold = round(results_df["ret_buy_hold"].values[0] * 100, 2)
    ret_strategy = round(results_df["ret_strategy"].values[0] * 100, 2)
    n_trades = len(trade_info_list) // 2
    last_trade_date = results_df["last_trade_date"].values[0]
    last_trade_type = results_df["last_trade_type"].values[0]
    last_trade_price = results_df["last_trade_price"].values[0]
    if last_trade_price is not None:
        last_trade_price = round(last_trade_price, 2)

    print("##################################################################")
    print(f"### Results RET indicator for {ticker}")
    print(f"#- buy level: {buy_level}")
    print(f"#- buy frequency: {buy_frequency}")
    print(f"#- sell_level: {sell_level}")
    print(f"#- sell frequency: {sell_frequency}")
    print(f"#- ret_buy_hold: {ret_buy_hold}%")
    print(f"#- ret_strategy: {ret_strategy}%")
    print(f"#- n_trades: {n_trades}")
    print(f"#- last_trade_date: {last_trade_date}")
    print(f"#- last_trade_type: {last_trade_type}")
    print(f"#- last_trade_price: {last_trade_price}")

    _save_trades_chart(prices_df, trade_info_list, prefix="ret", ticker=ticker)


@company.command("update_all_strategies")
@click.argument("user_id", type=click.INT)
@click.argument("ticker", type=click.STRING)
def cli_update_all(user_id: int, ticker: str):
    update_all(user_id=user_id, ticker=ticker)
