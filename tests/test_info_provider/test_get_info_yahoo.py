import pandas as pd
import pytest

from market_valuation.company import Company
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter


@pytest.mark.integration
def test_YahooQueryAdapter():
    info_gateway = YahooQueryAdapter()
    company_obj = Company(gateway=info_gateway)
    company_obj.find_ticker("BPER Banca")
    company_name = "ARM HOLDINGS ADR"
    data_df = company_obj.find_ticker(company_name.split(" ")[0])
    ticker = data_df.symbol.values[0]
    assert isinstance(ticker, str), "!!! Error in find_ticker !!!"
    company_obj = Company(gateway=YahooQueryAdapter(), ticker="ARM")
    historic_prices_df = company_obj.get_historical_prices(ticker="ARM", period="max")
    assert isinstance(historic_prices_df, pd.DataFrame), (
        "!!! Error in get_historical_prices !!!"
    )
