import numpy as np
import pytest
import yahooquery as yq

from market_valuation.company import Company
from market_valuation.info_provider.get_damodaran_infos import GetDamodaranInfo
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter
from market_valuation.instrument import Frequency
from market_valuation.single_name.analysis_functions import (
    FundamentalAnalysis,
    PLStrategy,
    TechnicalAnalysis,
    compute_entry_exit_level_rsi_mfi,
    compute_ret,
    parallel_computing_ret,
)

#: Real Yahoo API; the offline versions are in test_dcf_fair_value.py,
# test_backtest_engine.py and tests/test_refactor
pytestmark = pytest.mark.integration


@pytest.fixture
def ticker() -> str:
    return "PST.MI"


def test_fair_value_company(ticker: str):
    ##### Test FinancialCalculation #####
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway, ticker=ticker)
    company_obj.get_historical_prices(ticker=ticker)
    country = company_obj.get_summary_profile()["country"]

    # Get input from excel (equity risk premium and wacc's element)
    erp_crp_tx_df = GetDamodaranInfo().get_erp_crp_tax_rate()
    debt_cost = GetDamodaranInfo().get_debt_cost()
    tax_rate = erp_crp_tx_df.loc[
        erp_crp_tx_df.Country == country, "Corporate Tax Rate"
    ].values[0]

    # Compute EV
    ev_engine = FundamentalAnalysis(erp_crp_tx_df, debt_cost, company_obj)
    # Get wacc
    wacc = ev_engine.compute_wacc()

    # Get elements for simulation
    simulation_element, _ = ev_engine.get_simulation_element()

    # Compute cashflow and continuation value
    cashflow_array, terminal_value, _ = ev_engine.compute_cashflow(
        revenues_path=np.array([900, 800, 1000]),
        simulation_element=simulation_element,
        tax_rate=tax_rate,
        wacc=wacc,
    )
    assert wacc > 0
    assert cashflow_array.shape == (3,)
    assert np.isfinite(cashflow_array).all() and np.isfinite(terminal_value)


def test_tech_indicator(ticker: str):
    instrument = yq.Ticker(ticker)
    prices = instrument.history(period="2y", interval="1d")
    prices = prices.reset_index()

    ##### RSI #####
    rsi_results_df = TechnicalAnalysis(prices).compute_rsi(62)
    final_df_tech_indicator = prices.join(rsi_results_df)
    final_df_tech_indicator = final_df_tech_indicator.dropna().reset_index(drop=True)
    final_df_tech_indicator["buy_level"] = 42
    final_df_tech_indicator["sell_level"] = 64
    col = rsi_results_df.columns[0]
    final_df_tech_indicator = compute_entry_exit_level_rsi_mfi(
        final_df_tech_indicator, col
    )
    # Compute profit/loss trading strategy with rsi
    _, _, trade_date = PLStrategy(final_df_tech_indicator).compute_pl()

    ##### MFI #####
    mfi_results_df = TechnicalAnalysis(prices).compute_mfi(17)
    final_df_tech_indicator = prices.join(mfi_results_df)
    final_df_tech_indicator = final_df_tech_indicator.dropna().reset_index(drop=True)
    final_df_tech_indicator["buy_level"] = 26
    final_df_tech_indicator["sell_level"] = 78
    col = mfi_results_df.columns[0]
    final_df_tech_indicator = compute_entry_exit_level_rsi_mfi(
        final_df_tech_indicator, col
    )
    # Compute profit/loss trading strategy with MFI
    ret_buy_hold, ret_strategy, trade_date = PLStrategy(
        final_df_tech_indicator
    ).compute_pl()

    assert np.isfinite(ret_buy_hold) and np.isfinite(ret_strategy)


def test_compute_tech_distribution_analysis(ticker: str):
    instrument = yq.Ticker(ticker)
    prices = instrument.history(period="max", interval="1d")
    prices = prices.reset_index()
    results_df, _ = compute_ret(
        prices=prices,
        params=[(-1.25, Frequency.MENSILE), (2.75, Frequency.GIORNALIERA)],
    )
    batch_results_df = parallel_computing_ret(
        min_buy_level=-2.75, min_sell_level=0.75, prices=prices
    )
    batch_results_df = batch_results_df.sort_values(
        by=["ret_strategy"], ascending=False
    ).reset_index(drop=True)
    assert results_df.shape[0] == 1
    assert np.isfinite(batch_results_df["ret_strategy"]).all()
