import pytest

from market_valuation.cmd_cli import (
    backtest_all,
    backtesting_elliott_waves,
    backtesting_ret,
    compute_fair_value,
    update_all,
    update_ew_strategy,
)
from market_valuation.company import Company
from market_valuation.db.crud import get_table
from market_valuation.db.main import get_db
from market_valuation.db.models import StocksSimulationElliottWaves
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter
from market_valuation.instrument import Frequency
from market_valuation.single_name.utils import (
    compute_trades_and_performance_distribution_analysis,
)

#: Real Yahoo API; the offline versions are in tests/test_refactor
pytestmark = pytest.mark.integration


def test_backtest_all():
    ticker_list = ["AAPL", "ENEL.MI", "7974.T"]
    for ticker in ticker_list:
        print(f"test backtest all: {ticker}")
        #: The services catch the errors and return an empty dict
        _, rsi_mfi_dict, ret_dict, elliott_waves_dict = backtest_all(ticker=ticker)
        assert rsi_mfi_dict and ret_dict and elliott_waves_dict, ticker


def test_backtesting_elliott_waves():
    ticker_list = ["MSFT", "SAP.DE", "ISP.MI"]
    user_id = 1
    for ticker in ticker_list:
        assert backtesting_elliott_waves(ticker=ticker, user_id=user_id), ticker


def test_backtesting_ret():
    ticker = "MSFT"
    distribution_str_results_dict = backtesting_ret(ticker=ticker, user_id=1)
    freq_buy = distribution_str_results_dict.get("freq_buy")
    buy_level = distribution_str_results_dict.get("buy_level")
    freq_sell = distribution_str_results_dict.get("freq_sell")
    sell_level = distribution_str_results_dict.get("sell_level")
    params = [
        (buy_level, Frequency[freq_buy]),
        (sell_level, Frequency[freq_sell]),
    ]
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    historic_prices_df = company_obj.get_historical_prices(ticker=ticker, period="max")
    _ = compute_trades_and_performance_distribution_analysis(
        prices_analysis=historic_prices_df, params=params
    )


def test_compute_fair_value():
    dict_strategy = compute_fair_value(ticker="ENEL.MI")
    assert isinstance(dict_strategy, dict), "!!! Error in compute_fair_value !!!"


def test_update_ew_strategy():
    ticker = "MSFT"
    #: The test DB starts empty: save a first analysis to update
    assert backtesting_elliott_waves(ticker=ticker, user_id=1)
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    historic_prices_df = company_obj.get_historical_prices(ticker=ticker, period="max")
    with get_db() as db_session:
        ew_strategy_df = get_table(
            db_session=db_session,
            model=StocksSimulationElliottWaves,
        )
    ew_strategy_df = ew_strategy_df.loc[ew_strategy_df.ticker == ticker].reset_index(
        drop=True
    )
    ew_strategy_df = ew_strategy_df.loc[
        ew_strategy_df.maxStrategyRetEW == ew_strategy_df.maxStrategyRetEW.max()
    ].reset_index(drop=True)
    short_name = ew_strategy_df.shortName.values[0]
    update_ew_strategy(
        ew_strategy_df=ew_strategy_df,
        historic_prices_df=historic_prices_df,
        user_id=1,
        ticker=ticker,
        short_name=short_name,
    )


def test_update_all():
    update_all(user_id=1, ticker="MSFT")
