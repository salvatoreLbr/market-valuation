import time

import pandas as pd

from market_valuation.company import Company
from market_valuation.db.gateway import DBGateway
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter
from market_valuation.single_name.backtesting_strategy import BackTesting


def main():
    ticker = "A2A.MI"
    start_time = time.time()
    company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
    data_gateway = DBGateway()
    backtesting_engine = BackTesting(company=company_obj, data_gateway=data_gateway)
    # dict_strategy_simulated_ev = backtesting_engine.compute_simulated_ev()
    dict_strategy_tech_analysis = backtesting_engine.backtesting_rsi_mfi_strategy()
    #: Create chart
    trade_rsi_df = pd.DataFrame(
        dict_strategy_tech_analysis["trade_rsi_list"],
        columns=["date_trade", "type_trade", "price_trade"],
    )
    assert isinstance(trade_rsi_df, pd.DataFrame), (
        "!!! Error in backtesting_rsi_mfi_strategy !!!"
    )
    trade_mfi_df = pd.DataFrame(
        dict_strategy_tech_analysis["trade_mfi_list"],
        columns=["date_trade", "type_trade", "price_trade"],
    )
    assert isinstance(trade_mfi_df, pd.DataFrame), (
        "!!! Error in backtesting_rsi_mfi_strategy !!!"
    )
    historic_prices_df = company_obj.get_historical_prices(period="2y", interval="1d")
    assert isinstance(historic_prices_df, pd.DataFrame), (
        "!!! Error in backtesting_rsi_mfi_strategy !!!"
    )

    print("##-- Execution time: ", time.time() - start_time)


if __name__ == "__main__":
    main()
