"""Fair value (DCF) tests: WACC, cash flows, EV, Monte Carlo and the
``BackTesting.compute_simulated_ev`` orchestration.

Offline: Yahoo is replaced by a fake gateway / patched fetch helpers, the
Damodaran tables by small synthetic DataFrames, the DB gateway by a mock and
the DB engine (created at import of ``db.main``) by in-memory SQLite.

Reference numbers are computed by hand (literals or explicit formulas in the
test), never by calling the code under test.
"""

import importlib
from datetime import date, timedelta
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import sqlalchemy
import streamlit as st

from market_valuation.company import (
    Assets,
    BalanceSheet,
    CashFlow,
    Company,
    Costs,
    FinancialDataGateway,
    IncomeStatements,
    Info,
    Liabilities,
    Revenues,
)
from market_valuation.info_provider import get_info_yahoo as gy
from market_valuation.info_provider.cache import clear_all_caches
from market_valuation.montecarlo_engine import DEFAULT_SEED, MonteCarloEngine
from market_valuation.single_name.analysis_functions import (
    DEFAULT_RISK_FREE_RATE,
    FundamentalAnalysis,
    compute_ev,
)


def import_offline(module_name: str):
    """Import a module that touches the DB at import time, without a DB."""
    if not st.secrets.load_if_toml_exists():
        st.secrets._secrets = {}
    real_create_engine = sqlalchemy.create_engine
    with mock.patch(
        "sqlalchemy.create_engine",
        lambda *args, **kwargs: real_create_engine("sqlite://"),
    ):
        return importlib.import_module(module_name)


bts = import_offline("market_valuation.single_name.backtesting_strategy")
schemas = importlib.import_module("market_valuation.db.schemas")
models = importlib.import_module("market_valuation.db.models")

M = 1e6  #: constructors take raw units, objects store millions


#########################
#### Fixtures ###########
#########################
def make_erp_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Country": ["Italy", "Germany", "United States"],
            "Moody's rating": ["Baa2", "Aaa", "Aa1"],
            "Adj. Default Spread": [0.016, 0.0, 0.002],
            "Equity Risk Premium": [0.06, 0.045, 0.045],
            "Country Risk Premium": [0.02, 0.0, 0.002],
            "Corporate Tax Rate": [0.24, 0.30, 0.25],
        }
    )


def make_debt_cost_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Industry Name": [
                "Auto & Truck",
                "Software (System & Application)",
                "Grand Total",
                "Total Market (without financials)",
            ],
            "Cost of Debt": [0.045, 0.05, 0.07, 0.06],
        }
    )


class StubCompany:
    """Minimal Company stand-in for FundamentalAnalysis (series in millions)."""

    def __init__(
        self,
        revenues_list=None,
        costs_list=None,
        depreciation_list=None,
        capex_list=None,
        op_current_assets_list=None,
        current_liabilities_list=None,
        financial_debt: float = 300.0,
        net_debt: float = 150.0,
        book_equity: float = 900.0,
        beta: float = 1.2,
        summary_profile_dict=None,
        risk_free_rate=0.045,
    ):
        years_list = [2021, 2022, 2023, 2024]
        self.revenues_list = revenues_list or list(
            zip(years_list, [1000.0, 1100.0, 1210.0, 1331.0])
        )
        self.costs_list = costs_list or list(
            zip(years_list, [800.0, 880.0, 968.0, 1064.8])
        )
        self.depreciation_list = depreciation_list or list(
            zip(years_list, [30.0, 35.0, 40.0, 50.0])
        )
        self.capex_list = (
            capex_list
            if capex_list is not None
            else list(zip(years_list, [50.0, 55.0, 60.5, 66.55]))
        )
        self.op_current_assets_list = (
            op_current_assets_list
            if op_current_assets_list is not None
            else list(zip(years_list, [200.0, 220.0, 242.0, 266.2]))
        )
        self.current_liabilities_list = (
            current_liabilities_list
            if current_liabilities_list is not None
            else list(zip(years_list, [160.0, 176.0, 193.6, 212.96]))
        )
        self.financial_debt = financial_debt
        self.net_debt = net_debt
        self.book_equity = book_equity
        self.beta = beta
        self.summary_profile_dict = (
            summary_profile_dict
            if summary_profile_dict is not None
            else {"country": "Italy", "industry": "Auto & Truck"}
        )
        self.risk_free_rate = risk_free_rate

    def get_summary_profile(self):
        return dict(self.summary_profile_dict)

    def get_info(self):
        return SimpleNamespace(beta=self.beta)

    def get_financial_debt(self, **kwargs):
        return [(2023, 999.0), (2024, self.financial_debt)]

    def get_net_debt(self, **kwargs):
        return [(2023, 999.0), (2024, self.net_debt)]

    def get_book_equity(self, **kwargs):
        return [(2023, 999.0), (2024, self.book_equity)]

    def get_revenues(self, **kwargs):
        return list(self.revenues_list)

    def get_costs(self, **kwargs):
        return list(self.costs_list)

    def get_depreciation(self, **kwargs):
        return list(self.depreciation_list)

    def get_capex(self, **kwargs):
        return list(self.capex_list)

    def get_operating_current_assets(self, **kwargs):
        return list(self.op_current_assets_list)

    def get_current_liabilities(self, **kwargs):
        return list(self.current_liabilities_list)

    def get_operating_current_liabilities(self, **kwargs):
        return list(self.current_liabilities_list)

    def get_risk_free_rate(self):
        return self.risk_free_rate


def make_fa(**kwargs) -> FundamentalAnalysis:
    return FundamentalAnalysis(
        erp_crp_tx_df=make_erp_df(),
        debt_cost_df=make_debt_cost_df(),
        company=StubCompany(**kwargs),
    )


#: Hand example for the cash flows (see test_compute_ev_hand_computed)
HAND_SIM_ELEMENT_DICT = {
    "revenue_t": 100.0,
    "costs_ratio": 0.8,
    "capex_ratio": 0.05,
    "credit_ratio": 0.2,
    "payables_ratio": 0.1,
    "ccn_t": 10.0,
    "depreciation": 4.0,
}


#########################
#### WACC ###############
#########################
def test_tax_rate_is_country_corporate_rate():
    assert make_fa().get_tax_rate() == pytest.approx(0.24)


def test_tax_rate_and_erp_unknown_country_use_table_mean():
    fa_obj = make_fa(summary_profile_dict={"country": "Atlantis", "industry": ""})
    assert fa_obj.get_tax_rate() == pytest.approx((0.24 + 0.30 + 0.25) / 3)
    # re = rf + beta * mean(ERP)
    assert fa_obj.compute_cost_of_equity(0.04) == pytest.approx(
        0.04 + 1.2 * (0.06 + 0.045 + 0.045) / 3
    )


def test_tax_rate_missing_summary_profile():
    """Company.get_summary_profile returns {} on provider errors."""
    fa_obj = make_fa(summary_profile_dict={})
    assert fa_obj.country == ""
    assert fa_obj.get_tax_rate() == pytest.approx((0.24 + 0.30 + 0.25) / 3)


def test_cost_of_equity_capm_does_not_add_crp():
    fa_obj = make_fa()
    # 0.045 + 1.2 * 0.06 = 0.117 (CRP 0.02 already inside the ERP)
    assert fa_obj.compute_cost_of_equity(0.045) == pytest.approx(0.117)


def test_cost_of_debt_exact_industry():
    assert make_fa().compute_cost_of_debt() == pytest.approx(0.045)


def test_cost_of_debt_missing_industry_uses_total_market():
    fa_obj = make_fa(summary_profile_dict={"country": "Italy", "industry": ""})
    assert fa_obj.compute_cost_of_debt() == pytest.approx(0.06)
    fa_obj = make_fa(summary_profile_dict={"country": "Italy"})
    assert fa_obj.compute_cost_of_debt() == pytest.approx(0.06)


def test_cost_of_debt_fuzzy_match():
    fa_obj = make_fa(
        summary_profile_dict={"country": "Italy", "industry": "Software—Application"}
    )
    assert fa_obj.compute_cost_of_debt() == pytest.approx(0.05)


def test_wacc_hand_computed_with_market_equity():
    fa_obj = make_fa()
    wacc = fa_obj.compute_wacc(market_equity=2000.0)
    # re = 0.045 + 1.2*0.06 = 0.117; E=2000, D=300; rd=0.045; t=0.24
    expected = 0.117 * 2000 / 2300 + 0.045 * (1 - 0.24) * 300 / 2300
    assert wacc == pytest.approx(expected)
    assert fa_obj.risk_free_rate == pytest.approx(0.045)
    assert fa_obj.cost_of_equity == pytest.approx(0.117)
    assert fa_obj.cost_of_debt == pytest.approx(0.045)


@pytest.mark.parametrize("market_equity", [None, 0.0, -5.0])
def test_wacc_falls_back_to_book_equity(market_equity):
    fa_obj = make_fa()
    wacc = fa_obj.compute_wacc(market_equity=market_equity)
    # E = book equity 900, D = 300
    expected = 0.117 * 900 / 1200 + 0.045 * 0.76 * 300 / 1200
    assert wacc == pytest.approx(expected)


def test_wacc_explicit_tax_rate():
    fa_obj = make_fa()
    wacc = fa_obj.compute_wacc(tax_rate=0.0, market_equity=2000.0)
    assert wacc == pytest.approx(0.117 * 2000 / 2300 + 0.045 * 300 / 2300)


def test_wacc_zero_financial_debt_equals_cost_of_equity():
    fa_obj = make_fa(financial_debt=0.0)
    assert fa_obj.compute_wacc(market_equity=2000.0) == pytest.approx(0.117)
    assert fa_obj.compute_wacc() == pytest.approx(0.117)


def test_wacc_risk_free_fallback_when_unavailable():
    fa_obj = make_fa(risk_free_rate=None, financial_debt=0.0)
    wacc = fa_obj.compute_wacc(market_equity=1000.0)
    assert fa_obj.risk_free_rate == DEFAULT_RISK_FREE_RATE == 0.04
    assert wacc == pytest.approx(0.04 + 1.2 * 0.06)


def test_wacc_risk_free_from_company_and_explicit_override():
    fa_obj = make_fa(risk_free_rate=0.03, financial_debt=0.0)
    assert fa_obj.compute_wacc(market_equity=1.0) == pytest.approx(0.03 + 0.072)
    assert fa_obj.compute_wacc(market_equity=1.0, risk_free_rate=0.05) == pytest.approx(
        0.05 + 0.072
    )


def test_wacc_uses_latest_capital_structure():
    fa_obj = make_fa()
    assert fa_obj.financial_debt == 300.0
    assert fa_obj.net_debt == 150.0
    assert fa_obj.book_equity == 900.0


def test_wacc_non_positive_capital_returns_cost_of_equity():
    fa_obj = make_fa(financial_debt=0.0, book_equity=-50.0)
    assert fa_obj.compute_wacc() == pytest.approx(0.117)


#########################
#### Simulation element #
#########################
def test_simulation_element_hand_computed():
    sim_dict, balance_dict = make_fa().get_simulation_element()
    assert sim_dict["revenue_t"] == pytest.approx(1331.0)
    assert sim_dict["costs_ratio"] == pytest.approx(0.8)
    assert sim_dict["capex_ratio"] == pytest.approx(0.05)
    assert sim_dict["credit_ratio"] == pytest.approx(0.2)
    assert sim_dict["payables_ratio"] == pytest.approx(0.2)
    assert sim_dict["ccn_t"] == pytest.approx(266.2 - 212.96)
    #: most recent depreciation, not the first or the mean
    assert sim_dict["depreciation"] == pytest.approx(50.0)
    assert set(balance_dict) == {
        "depreciation_list",
        "attivo_a_breve",
        "passivo_a_breve",
    }


def test_simulation_element_zero_or_missing_capex():
    sim_dict, _ = make_fa(
        capex_list=[(2021, 0.0), (2022, 0.0), (2023, 0.0), (2024, 0.0)]
    ).get_simulation_element()
    assert sim_dict["capex_ratio"] == 0
    sim_dict, _ = make_fa(capex_list=[]).get_simulation_element()
    assert sim_dict["capex_ratio"] == 0


def test_simulation_element_capex_shorter_series_aligned_on_latest():
    sim_dict, _ = make_fa(
        capex_list=[(2023, 121.0), (2024, 133.1)]
    ).get_simulation_element()
    assert sim_dict["capex_ratio"] == pytest.approx(0.1)


def test_simulation_element_empty_payables():
    sim_dict, _ = make_fa(current_liabilities_list=[]).get_simulation_element()
    assert sim_dict["payables_ratio"] == 0
    assert sim_dict["ccn_t"] == pytest.approx(266.2)


def test_simulation_element_empty_current_assets():
    sim_dict, _ = make_fa(op_current_assets_list=[]).get_simulation_element()
    assert sim_dict["credit_ratio"] == 0
    assert sim_dict["ccn_t"] == pytest.approx(-212.96)


def test_simulation_element_shorter_balance_sheet_same_last_year():
    sim_dict, _ = make_fa(
        op_current_assets_list=[(2023, 242.0), (2024, 266.2)],
        current_liabilities_list=[(2023, 193.6), (2024, 212.96)],
    ).get_simulation_element()
    assert sim_dict["credit_ratio"] == pytest.approx(0.2)
    assert sim_dict["payables_ratio"] == pytest.approx(0.2)


def test_simulation_element_balance_sheet_different_years_aligned_by_year():
    """Balance sheet 2020-2023, income statement 2021-2024.

    Every balance-sheet year has receivables = 0.2 * revenues of the same
    year: matching by year (theory) gives 0.2.
    """
    rev_by_year_dict = {2020: 900.0, 2021: 1000.0, 2022: 1100.0, 2023: 1210.0}
    sim_dict, _ = make_fa(
        op_current_assets_list=[(y, 0.2 * v) for y, v in rev_by_year_dict.items()],
    ).get_simulation_element()
    assert sim_dict["credit_ratio"] == pytest.approx(0.2)


def test_simulation_element_revenue_zero_ratios_aligned_by_year():
    """A zero revenue (missing year) must not shift the year alignment."""
    sim_dict, _ = make_fa(
        revenues_list=[(2021, 1000.0), (2022, 0.0), (2023, 1210.0), (2024, 1331.0)],
    ).get_simulation_element()
    # costs are 0.8 * revenues in every year with a revenue
    assert sim_dict["costs_ratio"] == pytest.approx(0.8)


#########################
#### Cash flows / EV ####
#########################
def test_compute_ev_hand_computed():
    """t = 0.25, WACC = 10%, revenues 100, 110, 121.

    year | rev | cost | EBIT | NOPAT | NWC   | dNWC | capex | FCFF
       1 | 100 | 80   | 20   | 15    | 12    | 2    | 5     | 12
       2 | 110 | 88   | 22   | 16.5  | 13.2  | 1.2  | 5.5   | 13.8
       3 | 121 | 96.8 | 24.2 | 18.15 | 14.52 | 1.32 | 6.05  | 14.78
    NWC = 0.2*rev - 0.1*cost; dNWC_1 vs ccn_t = 10; FCFF = NOPAT + 4 - capex - dNWC
    TV = 18.15 / 0.1 = 181.5
    """
    revenues_array = np.array([100.0, 110.0, 121.0])
    fcff_array, tv, detail_list = FundamentalAnalysis.compute_cashflow(
        revenues_array, HAND_SIM_ELEMENT_DICT, 0.25, 0.10
    )
    np.testing.assert_allclose(fcff_array, [12.0, 13.8, 14.78])
    assert tv == pytest.approx(181.5)
    assert isinstance(tv, float)
    expected_ev = 12 / 1.1 + 13.8 / 1.1**2 + 14.78 / 1.1**3 + 181.5 / 1.1**3
    ev, detail_list = compute_ev(HAND_SIM_ELEMENT_DICT, 0.25, 0.10, revenues_array)
    assert isinstance(ev, float)
    assert ev == pytest.approx(expected_ev)
    assert ev == pytest.approx(169.782118708, rel=1e-9)
    assert len(detail_list) == 3
    np.testing.assert_allclose([d["costs"] for d in detail_list], [80, 88, 96.8])
    np.testing.assert_allclose([d["ebit"] for d in detail_list], [20, 22, 24.2])
    np.testing.assert_allclose([d["ebitda"] for d in detail_list], [24, 26, 28.2])
    np.testing.assert_allclose([d["capex"] for d in detail_list], [5, 5.5, 6.05])
    np.testing.assert_allclose([d["deltaCcn"] for d in detail_list], [2, 1.2, 1.32])
    np.testing.assert_allclose([d["fcf"] for d in detail_list], [12, 13.8, 14.78])
    assert all(d["taxRate"] == 0.25 for d in detail_list)


def test_compute_ev_negative_ebit_no_negative_taxes():
    sim_dict = dict(HAND_SIM_ELEMENT_DICT, costs_ratio=1.2, capex_ratio=0.0)
    sim_dict.update(credit_ratio=0.0, payables_ratio=0.0, ccn_t=0.0, depreciation=0.0)
    revenues_array = np.array([100.0, 100.0, 100.0])
    fcff_array, tv, _detail_list = FundamentalAnalysis.compute_cashflow(
        revenues_array, sim_dict, 0.25, 0.10
    )
    # EBIT = -20 each year, no tax credit: NOPAT = -20 = FCFF
    np.testing.assert_allclose(fcff_array, [-20.0, -20.0, -20.0])
    assert tv == pytest.approx(-200.0)
    ev, _ = compute_ev(sim_dict, 0.25, 0.10, revenues_array)
    expected = -20 / 1.1 - 20 / 1.21 - 20 / 1.331 - 200 / 1.331
    assert ev == pytest.approx(expected)


def test_compute_ev_zero_capex():
    sim_dict = dict(HAND_SIM_ELEMENT_DICT, capex_ratio=0.0, depreciation=0.0)
    sim_dict.update(credit_ratio=0.0, payables_ratio=0.0, ccn_t=0.0)
    revenues_array = np.array([100.0, 100.0, 100.0])
    sim_dict["costs_ratio"] = 0.9  # EBIT 10, NOPAT 5 at t = 50%
    fcff_array, _, _ = FundamentalAnalysis.compute_cashflow(
        revenues_array, sim_dict, 0.5, 0.1
    )
    np.testing.assert_allclose(fcff_array, [5.0, 5.0, 5.0])


def test_compute_ev_2d_matches_1d_row_by_row():
    rng_obj = np.random.default_rng(7)
    paths_array = 100 * np.exp(np.cumsum(rng_obj.normal(0.05, 0.2, (50, 4)), axis=1))
    ev_array, detail_list = compute_ev(HAND_SIM_ELEMENT_DICT, 0.24, 0.09, paths_array)
    assert isinstance(ev_array, np.ndarray)
    assert ev_array.shape == (50,)
    assert detail_list == []
    ev_1d_list = [
        compute_ev(HAND_SIM_ELEMENT_DICT, 0.24, 0.09, row_array)[0]
        for row_array in paths_array
    ]
    np.testing.assert_allclose(ev_array, ev_1d_list, rtol=1e-12)
    fcff_2d_array, tv_array, _ = FundamentalAnalysis.compute_cashflow(
        paths_array, HAND_SIM_ELEMENT_DICT, 0.24, 0.09
    )
    assert fcff_2d_array.shape == (50, 4)
    assert tv_array.shape == (50,)


def test_compute_ev_independent_vectorized_reference():
    """Explicit FCFF/EV formula for 4 years, written independently."""
    rev_array = np.array([[100.0, 120.0, 90.0, 130.0], [10.0, 11.0, 12.0, 13.0]])
    s_dict = HAND_SIM_ELEMENT_DICT
    t, w = 0.3, 0.08
    expected_list = []
    for row_array in rev_array:
        nwc_prev = s_dict["ccn_t"]
        pv = 0.0
        for year, rev in enumerate(row_array, start=1):
            cost = s_dict["costs_ratio"] * rev
            ebit = rev - cost
            nopat = ebit - max(ebit, 0) * t
            nwc = s_dict["credit_ratio"] * rev - s_dict["payables_ratio"] * cost
            fcff = (
                nopat
                + s_dict["depreciation"]
                - s_dict["capex_ratio"] * rev
                - (nwc - nwc_prev)
            )
            nwc_prev = nwc
            pv += fcff / (1 + w) ** year
        pv += nopat / w / (1 + w) ** len(row_array)
        expected_list.append(pv)
    ev_array, _ = compute_ev(s_dict, t, w, rev_array)
    np.testing.assert_allclose(ev_array, expected_list, rtol=1e-12)


@pytest.mark.parametrize("revenues", [[100.0, 110.0], [100.0], [[1.0, 2.0]]])
def test_compute_ev_requires_three_years(revenues):
    with pytest.raises(Exception, match="at least 3"):
        compute_ev(HAND_SIM_ELEMENT_DICT, 0.25, 0.1, np.array(revenues))


@pytest.mark.parametrize("wacc", [0.0, -0.05])
def test_compute_ev_requires_positive_wacc(wacc):
    with pytest.raises(ValueError):
        compute_ev(HAND_SIM_ELEMENT_DICT, 0.25, wacc, np.array([1.0, 2.0, 3.0]))


def test_compute_cashflow_does_not_mutate_input():
    revenues_array = np.array([100.0, 110.0, 121.0])
    copy_array = revenues_array.copy()
    sim_copy_dict = dict(HAND_SIM_ELEMENT_DICT)
    compute_ev(HAND_SIM_ELEMENT_DICT, 0.25, 0.1, revenues_array)
    np.testing.assert_array_equal(revenues_array, copy_array)
    assert sim_copy_dict == HAND_SIM_ELEMENT_DICT


#########################
#### Monte Carlo ########
#########################
def test_montecarlo_shape_and_reproducibility():
    kwargs_dict = {
        "initial_value": 100.0,
        "r": 0.05,
        "q": 0,
        "sigma": 0.2,
        "dt": 1,
        "n_steps": 3,
    }
    a_array = MonteCarloEngine(n_paths=1000, **kwargs_dict).simulate()
    b_array = MonteCarloEngine(n_paths=1000, **kwargs_dict).simulate()
    assert a_array.shape == (1000, 3)
    np.testing.assert_array_equal(a_array, b_array)
    c_array = MonteCarloEngine(n_paths=1000, seed=99, **kwargs_dict).simulate()
    assert not np.array_equal(a_array, c_array)
    assert DEFAULT_SEED == 1234


def test_montecarlo_gbm_formula_independent():
    s0, r, q, sigma, dt = 100.0, 0.08, 0.01, 0.3, 0.5
    sim_array = MonteCarloEngine(s0, r, q, sigma, dt, 4, 20, seed=5).simulate()
    z_array = np.random.default_rng(5).standard_normal((20, 4))
    expected_array = s0 * np.exp(
        np.cumsum((r - q - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * z_array, axis=1)
    )
    np.testing.assert_allclose(sim_array, expected_array)


def test_montecarlo_mean_matches_gbm_expectation():
    sim_array = MonteCarloEngine(100.0, 0.1, 0, 0.2, 1, 3, 200_000).simulate()
    # E[S_t] = S0 exp(r t)
    np.testing.assert_allclose(
        sim_array.mean(axis=0), 100 * np.exp(0.1 * np.arange(1, 4)), rtol=5e-3
    )
    assert (sim_array > 0).all()


#########################
#### Company / BalanceSheet
#########################
def make_balance_sheet(
    year,
    total_debt,
    equity,
    cash,
    sti,
    receivables,
    payables,
    lease=0.0,
    common=0.0,
    retained=0.0,
):
    assets_obj = Assets(
        cash_and_equivalents=cash * M,
        other_short_term_investment=sti * M,
        accounts_receivable=receivables * M,
        inventory=10 * M,
        year=year,
    )
    liabilities_obj = Liabilities(
        accounts_payable=payables * M,
        current_capital_lease_obligation=lease * M,
        common_stock=common * M,
        retained_earnings=retained * M,
        year=year,
    )
    return BalanceSheet(
        year=year,
        month=12,
        assets=assets_obj,
        liabilities=liabilities_obj,
        total_debt=total_debt * M,
        stockholders_equity=equity * M,
    )


class FakeGateway(FinancialDataGateway):
    def __init__(self, balance_sheet_list=None, rf=0.045, rf_exc=None):
        self.balance_sheet_list = balance_sheet_list or []
        self.rf = rf
        self.rf_exc = rf_exc
        self.income_statement_list = []
        self.cash_flow_list = []
        self.info_obj = Info()
        self.prices_df = pd.DataFrame()
        self.summary_profile_dict = {}
        self.find_df = pd.DataFrame()

    def get_risk_free_rate(self):
        if self.rf_exc is not None:
            raise self.rf_exc
        return self.rf

    def find_ticker(self, company, country=None):
        return self.find_df

    def get_info(self, ticker):
        return self.info_obj

    def get_summary_profile(self, ticker):
        return dict(self.summary_profile_dict)

    def get_balance_sheet(self, ticker, frequency=None, trailing=None, currency="EUR"):
        return list(self.balance_sheet_list)

    def get_income_statement(
        self, ticker, frequency=None, trailing=None, currency="EUR"
    ):
        return list(self.income_statement_list)

    def get_historical_prices(
        self,
        ticker,
        period=None,
        interval=None,
        start=None,
        end=None,
        adj_timezone=None,
        adj_ohlc=None,
    ):
        return self.prices_df.copy()

    def get_cash_flow(self, ticker, frequency=None, trailing=None, currency="EUR"):
        return list(self.cash_flow_list)


def test_balance_sheet_new_fields_and_methods():
    bs_obj = make_balance_sheet(
        2024, 300, 900, cash=100, sti=50, receivables=200, payables=150
    )
    assert bs_obj.total_debt == pytest.approx(300)
    assert bs_obj.stockholders_equity == pytest.approx(900)
    assert bs_obj.get_book_equity() == pytest.approx(900)
    assert bs_obj.get_net_debt() == pytest.approx(300 - 100 - 50)
    # receivables 200 + inventory 10, cash and STI excluded
    assert bs_obj.assets.get_operating_current_assets() == pytest.approx(210)
    assert bs_obj.assets.get_current_assets() == pytest.approx(360)


def test_balance_sheet_nan_debt_equity_and_book_equity_fallback():
    bs_obj = make_balance_sheet(
        2024,
        np.nan,
        np.nan,
        cash=10,
        sti=0,
        receivables=0,
        payables=0,
        common=40,
        retained=60,
    )
    assert bs_obj.total_debt == 0
    assert bs_obj.stockholders_equity == 0
    assert bs_obj.get_book_equity() == pytest.approx(100)
    assert bs_obj.get_net_debt() == pytest.approx(-10)
    default_bs_obj = BalanceSheet(2024, 12, Assets(), Liabilities())
    assert default_bs_obj.total_debt == 0
    assert default_bs_obj.stockholders_equity == 0


def test_company_capital_structure_series_sorted_by_year():
    gateway_obj = FakeGateway(
        balance_sheet_list=[
            make_balance_sheet(2024, 300, 900, 100, 50, 200, 150),
            make_balance_sheet(2022, 250, 800, 80, 0, 180, 140),
            make_balance_sheet(2023, 280, 850, 90, 10, 190, 145),
        ]
    )
    company_obj = Company(gateway=gateway_obj, ticker="TST")
    assert company_obj.get_financial_debt() == [
        (2022, pytest.approx(250)),
        (2023, pytest.approx(280)),
        (2024, pytest.approx(300)),
    ]
    assert company_obj.get_net_debt(currency="USD") == [
        (2022, pytest.approx(170)),
        (2023, pytest.approx(180)),
        (2024, pytest.approx(150)),
    ]
    assert [v for _, v in company_obj.get_book_equity()] == pytest.approx(
        [800, 850, 900]
    )
    assert [v for _, v in company_obj.get_operating_current_assets()] == (
        pytest.approx([190, 200, 210])
    )


def test_company_series_require_ticker():
    company_obj = Company(gateway=FakeGateway())
    with pytest.raises(Exception, match="ticker"):
        company_obj.get_financial_debt()


def test_company_risk_free_rate_passthrough_and_errors():
    assert Company(gateway=FakeGateway(rf=0.042)).get_risk_free_rate() == 0.042
    assert Company(gateway=FakeGateway(rf=None)).get_risk_free_rate() is None
    company_obj = Company(gateway=FakeGateway(rf_exc=RuntimeError("down")))
    assert company_obj.get_risk_free_rate() is None


#########################
#### Yahoo risk-free ####
#########################
@pytest.fixture
def _clear_caches():
    clear_all_caches()
    yield
    clear_all_caches()


@pytest.mark.parametrize(
    "history, expected",
    [
        (pd.DataFrame({"close": [4.10, 4.25]}), 0.0425),
        (pd.DataFrame({"close": [4.10, np.nan]}), 0.041),
        (pd.DataFrame({"close": [25.0]}), None),
        (pd.DataFrame({"close": [0.0]}), None),
        (pd.DataFrame({"close": [-1.0]}), None),
        (pd.DataFrame(), None),
        ({"^TNX": "No data found"}, None),
        (None, None),
    ],
)
def test_yahoo_risk_free_rate(monkeypatch, _clear_caches, history, expected):
    call_list = []

    def fake_fetch_history(ticker, **kwargs):
        call_list.append((ticker, kwargs))
        return history

    monkeypatch.setattr(gy, "_fetch_history", fake_fetch_history)
    rate = gy.YahooQueryAdapter().get_risk_free_rate()
    if expected is None:
        assert rate is None
    else:
        assert rate == pytest.approx(expected)
    assert call_list[0][0] == "^TNX"


#########################
#### compute_simulated_ev
#########################
YEARS_LIST = [2021, 2022, 2023, 2024]


def make_full_company(
    revenues_list=(1000.0, 1100.0, 1210.0, 1331.0),
    costs_list=(800.0, 880.0, 968.0, 1064.8),
    years_list=YEARS_LIST,
    shares=100.0,
    forward_pe=15.0,
    rf=0.045,
):
    gateway_obj = FakeGateway(rf=rf)
    n_years = len(years_list)
    dep_list = ([25.0] * max(n_years - 4, 0) + [30.0, 35.0, 40.0, 50.0])[-n_years:]
    gateway_obj.income_statement_list = [
        IncomeStatements(
            year=y,
            month=12,
            costs=Costs(depreciation=d * M, total_expense=c * M, year=y),
            revenues=Revenues(total_revenue=r * M, year=y),
        )
        for y, r, c, d in zip(years_list, revenues_list, costs_list, dep_list)
    ]
    gateway_obj.cash_flow_list = [
        CashFlow(capital_expenditure=-0.05 * r * M, year=y)
        for y, r in zip(years_list, revenues_list)
    ]
    #: receivables = 0.2 * rev, payables = 0.2 * costs; cash 100, STI 50
    gateway_obj.balance_sheet_list = [
        make_balance_sheet(y, 300.0, 900.0, 100.0, 50.0, 0.2 * r - 10, 0.2 * c)
        for y, r, c in zip(years_list, revenues_list, costs_list)
    ]
    gateway_obj.info_obj = Info(
        enterprise_value=2000 * M,
        forward_pe=forward_pe,
        float_shares=90 * M,
        shares_outstanding=shares * M,
        beta=1.2,
        enterprise_to_revenue=1.5,
        yearly_change=12.3,
    )
    gateway_obj.summary_profile_dict = {"country": "Italy", "industry": "Auto & Truck"}
    gateway_obj.find_df = pd.DataFrame({"symbol": ["TST.MI"], "shortname": ["Test"]})
    n_weeks = 260
    close_array = 20 * (1 + 0.05 * np.sin(np.arange(n_weeks) / 3.0))
    close_array[-1] = 20.0
    start_date = date(2020, 1, 6)
    gateway_obj.prices_df = pd.DataFrame(
        {
            "date": [start_date + timedelta(weeks=i) for i in range(n_weeks)],
            "high": close_array * 1.01,
            "low": close_array * 0.99,
            "close": close_array,
        }
    )
    return Company(gateway=gateway_obj, ticker="TST.MI"), gateway_obj


def run_simulated_ev(company_obj):
    damodaran_obj = mock.MagicMock()
    damodaran_obj.get_erp_crp_tax_rate.return_value = make_erp_df()
    damodaran_obj.get_debt_cost.return_value = make_debt_cost_df()
    gateway_mock_obj = mock.MagicMock()
    #: snapshot of the summary at save time (the caller mutates it afterwards)
    gateway_mock_obj.saved_ev_list = []
    gateway_mock_obj.save_strategy_ev_info.side_effect = lambda record_dict: (
        gateway_mock_obj.saved_ev_list.append(dict(record_dict))
    )
    with mock.patch.object(bts, "GetDamodaranInfo", return_value=damodaran_obj):
        backtesting_obj = bts.BackTesting(
            company=company_obj, data_gateway=gateway_mock_obj
        )
        result_dict = backtesting_obj.compute_simulated_ev(currency="EUR")
    return result_dict, gateway_mock_obj


def independent_ev(rev_array, s_dict, t, w):
    """Independent vectorized FCFF/EV (rows = paths)."""
    rev_array = np.atleast_2d(rev_array)
    cost_array = s_dict["costs_ratio"] * rev_array
    ebit_array = rev_array - cost_array
    nopat_array = ebit_array - np.maximum(ebit_array, 0) * t
    nwc_array = (
        s_dict["credit_ratio"] * rev_array - s_dict["payables_ratio"] * cost_array
    )
    dnwc_array = np.diff(nwc_array, axis=1, prepend=s_dict["ccn_t"])
    fcff_array = (
        nopat_array
        + s_dict["depreciation"]
        - s_dict["capex_ratio"] * rev_array
        - dnwc_array
    )
    n = rev_array.shape[1]
    disc_array = 1 / (1 + w) ** np.arange(1, n + 1)
    return fcff_array @ disc_array + nopat_array[:, -1] / w / (1 + w) ** n


def test_compute_simulated_ev_full_hand_check():
    company_obj, gateway_obj = make_full_company()
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)

    #: Independent inputs
    s_dict = {
        "costs_ratio": 0.8,
        "capex_ratio": 0.05,
        "credit_ratio": 0.2,
        "payables_ratio": 0.2,
        "ccn_t": 0.2 * 1331 - 0.2 * 1064.8,
        "depreciation": 50.0,
    }
    t = 0.24
    market_equity = 20.0 * 100.0
    wacc = 0.117 * market_equity / (market_equity + 300) + 0.045 * (1 - t) * 300 / (
        market_equity + 300
    )
    net_debt = 300 - 150
    assert result_dict["wacc"] == pytest.approx(wacc)
    for key, value in s_dict.items():
        camel = {
            "costs_ratio": "costsRatio",
            "capex_ratio": "capexRatio",
            "credit_ratio": "creditRatio",
            "payables_ratio": "payablesRatio",
            "ccn_t": "ccnT",
            "depreciation": "depreciation",
        }[key]
        assert result_dict[camel] == pytest.approx(value), key
    assert result_dict["revenueT"] == pytest.approx(1331.0)

    #: r = mean growth of the last 4 revenues = 10%
    assert result_dict["mean_ret_revenues"] == "10.0%"

    #: Monte Carlo: dt=1, 3 steps, 1000 paths, default seed
    close_series = gateway_obj.prices_df["close"]
    sigma = close_series.pct_change().dropna().std() * np.sqrt(52)
    z_array = np.random.default_rng(DEFAULT_SEED).standard_normal((1000, 3))
    paths_array = 1331.0 * np.exp(
        np.cumsum((np.log1p(0.1) - sigma**2 / 2) + sigma * z_array, axis=1)
    )
    mean_ev = independent_ev(paths_array, s_dict, t, wacc).mean()
    assert result_dict["priceFromComputedEV"] == pytest.approx(
        round((mean_ev - net_debt) / 100, 2), abs=0.011
    )
    assert result_dict["priceYahooEV"] == pytest.approx((2000 - 150) / 100)
    assert result_dict["enterpriseValue"] == pytest.approx(2000)
    assert result_dict["sharesOutstanding"] == pytest.approx(100)
    assert result_dict["floatingShares"] == pytest.approx(90)
    assert result_dict["lastPrice"] == pytest.approx(round(20 * 0.99, 2))
    assert result_dict["firstPrice"] == pytest.approx(gateway_obj.prices_df["high"][0])
    assert result_dict["shortName"] == "Test"
    assert result_dict["strategyFromEV"] == (
        "buy" if (mean_ev - net_debt) / 100 > 20 * 0.99 else "sell"
    )
    assert result_dict["pe"] == 15.0 and result_dict["forwardPe"] == 15.0
    assert result_dict["strategyFromPe"] == "buy"
    assert result_dict["currency"] == "EUR"

    #: Per-year rows (historical revenues)
    gw_mock_obj.save_data_simulation_ev_list.assert_called_once()
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert [row["year"] for row in row_list] == YEARS_LIST
    ev_hist = float(
        independent_ev(np.array([1000.0, 1100.0, 1210.0, 1331.0]), s_dict, t, wacc)[0]
    )
    column_set = set(models.DataSimulationEV.__table__.columns.keys())
    for row_dict, year, dep in zip(row_list, YEARS_LIST, [30, 35, 40, 50]):
        assert set(row_dict) <= column_set
        assert row_dict["ev"] == pytest.approx(ev_hist)
        assert row_dict["stockPrice"] == pytest.approx((ev_hist - net_debt) / 100)
        assert row_dict["wacc"] == pytest.approx(wacc)
        assert row_dict["depreciation"] == pytest.approx(dep)
        assert row_dict["ticker"] == "TST.MI"
        assert row_dict["name"] == "Test"
    np.testing.assert_allclose(
        [r["currentAssets"] for r in row_list],
        [0.2 * r for r in [1000.0, 1100.0, 1210.0, 1331.0]],
    )

    #: Summary saved once and valid for the schema
    gw_mock_obj.save_strategy_ev_info.assert_called_once()
    saved_dict = gw_mock_obj.saved_ev_list[-1]
    schemas.StocksSimulationEVCreate(**saved_dict)
    column_set = set(models.StocksSimulationEV.__table__.columns.keys())
    assert set(saved_dict) <= column_set


def test_compute_simulated_ev_reproducible():
    company_obj, _ = make_full_company()
    first_dict, _ = run_simulated_ev(company_obj)
    second_dict, _ = run_simulated_ev(company_obj)
    assert first_dict["priceFromComputedEV"] == second_dict["priceFromComputedEV"]
    assert first_dict["wacc"] == second_dict["wacc"]


def test_compute_simulated_ev_growth_uses_last_four_revenues():
    company_obj, _ = make_full_company(
        revenues_list=(500.0, 1000.0, 1100.0, 1210.0, 1452.0),
        costs_list=(400.0, 800.0, 880.0, 968.0, 1161.6),
        years_list=[2020, 2021, 2022, 2023, 2024],
    )
    result_dict, _ = run_simulated_ev(company_obj)
    # last 4: 1000 -> 1100 -> 1210 -> 1452: growths 10%, 10%, 20%
    assert (
        result_dict["mean_ret_revenues"] == f"{round((0.1 + 0.1 + 0.2) / 3 * 100, 2)}%"
    )


def test_compute_simulated_ev_growth_with_zero_revenue():
    """A zero revenue (missing datum) must not produce a -100% growth."""
    company_obj, _ = make_full_company(
        revenues_list=(1000.0, 0.0, 1210.0, 1331.0),
    )
    result_dict, _ = run_simulated_ev(company_obj)
    # only the valid pair 1210 -> 1331 (+10%) is a meaningful growth
    assert result_dict["mean_ret_revenues"] == "10.0%"


def test_compute_simulated_ev_zero_shares():
    company_obj, _ = make_full_company(shares=0.0)
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    assert result_dict["priceYahooEV"] == 0
    assert result_dict["priceFromComputedEV"] == 0
    #: market equity unavailable -> book equity 900
    expected_wacc = 0.117 * 900 / 1200 + 0.045 * 0.76 * 300 / 1200
    assert result_dict["wacc"] == pytest.approx(expected_wacc)
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert all(row["stockPrice"] == 0 for row in row_list)


def test_compute_simulated_ev_risk_free_unavailable():
    company_obj, _ = make_full_company(rf=None)
    result_dict, _ = run_simulated_ev(company_obj)
    re = 0.04 + 1.2 * 0.06
    expected = re * 2000 / 2300 + 0.045 * 0.76 * 300 / 2300
    assert result_dict["wacc"] == pytest.approx(expected)


@pytest.mark.parametrize("forward_pe", [None, "", np.nan, 0.0, -5.0, "abc"])
def test_compute_simulated_ev_invalid_forward_pe(forward_pe):
    company_obj, _ = make_full_company(forward_pe=forward_pe)
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    assert result_dict["pe"] is None
    assert result_dict["forwardPe"] is None
    assert result_dict["strategyFromPe"] == "no available infos"
    saved_dict = gw_mock_obj.saved_ev_list[-1]
    schema_obj = schemas.StocksSimulationEVCreate(**saved_dict)
    assert schema_obj.pe is None and schema_obj.forwardPe is None


@pytest.mark.parametrize(
    "forward_pe, expected", [(15.0, "buy"), ("18.5", "buy"), (40.0, "sell")]
)
def test_compute_simulated_ev_valid_forward_pe(forward_pe, expected):
    # r = 10%: 40 -> (40-20)/20 = 1 > 0.1 -> sell
    company_obj, _ = make_full_company(forward_pe=forward_pe)
    result_dict, _ = run_simulated_ev(company_obj)
    assert result_dict["pe"] == pytest.approx(float(forward_pe))
    assert result_dict["strategyFromPe"] == expected


#########################
#### Schema #############
#########################
def test_schema_pe_optional():
    base_dict = {
        "userId": 1,
        "ticker": "T",
        "shortName": "T",
        "analysisDate": "2026-01-01T00:00:00",
        "firstDatePrice": date(2020, 1, 1),
        "firstPrice": 1.0,
        "lastDatePrice": date(2024, 1, 1),
        "lastPrice": 1.0,
        "wacc": 0.1,
        "revenueT": 1.0,
        "costsRatio": 0.8,
        "capexRatio": 0.05,
        "creditRatio": 0.2,
        "payablesRatio": 0.2,
        "ccnT": 1.0,
        "depreciation": 1.0,
        "enterpriseValue": 1.0,
        "sharesOutstanding": 1.0,
        "floatingShares": 1.0,
        "enterpriseToRevenue": 1.0,
        "priceYahooEV": 1.0,
        "priceFromComputedEV": 1.0,
        "strategyFromEV": "buy",
        "strategyFromPe": "x",
        "currency": "EUR",
    }
    schema_obj = schemas.StocksSimulationEVCreate(**base_dict)
    assert schema_obj.pe is None and schema_obj.forwardPe is None
    schema_obj = schemas.StocksSimulationEVCreate(**base_dict, pe=None, forwardPe=None)
    assert schema_obj.pe is None
    schema_obj = schemas.StocksSimulationEVCreate(**base_dict, pe=12.5, forwardPe="13")
    assert schema_obj.pe == 12.5 and schema_obj.forwardPe == 13.0


#########################
#### Re-verification ####
#########################
def test_liabilities_operating_current_excludes_leases():
    liabilities_obj = Liabilities(
        accounts_payable=100 * M,
        other_payable=20 * M,
        current_capital_lease_obligation=30 * M,
        short_term_provisions=5 * M,
        other_current_liabilities=7 * M,
        long_term_debt=500 * M,
    )
    assert liabilities_obj.get_operating_current_liabilities() == pytest.approx(132)
    #: the total still includes leases
    assert liabilities_obj.get_current_liabilities() == pytest.approx(162)
    nan_obj = Liabilities(accounts_payable=np.nan, other_payable=np.nan)
    assert nan_obj.get_operating_current_liabilities() == 0


def test_company_operating_current_liabilities_sorted_by_year():
    gateway_obj = FakeGateway(
        balance_sheet_list=[
            make_balance_sheet(2024, 300, 900, 100, 50, 200, 150, lease=40),
            make_balance_sheet(2023, 280, 850, 90, 10, 190, 145, lease=35),
        ]
    )
    company_obj = Company(gateway=gateway_obj, ticker="TST")
    assert company_obj.get_operating_current_liabilities(currency="EUR") == [
        (2023, pytest.approx(145)),
        (2024, pytest.approx(150)),
    ]
    assert [v for _, v in company_obj.get_current_liabilities()] == pytest.approx(
        [180, 190]
    )
    with pytest.raises(Exception, match="ticker"):
        Company(gateway=FakeGateway()).get_operating_current_liabilities()


def test_fundamental_analysis_uses_operating_liabilities_real_company():
    """End to end with a real Company: leases must not enter the NWC."""
    company_obj, gateway_obj = make_full_company()
    for bs_obj in gateway_obj.balance_sheet_list:
        bs_obj.liabilities.current_capital_lease_obligation = 1000.0
    fa_obj = FundamentalAnalysis(make_erp_df(), make_debt_cost_df(), company_obj)
    sim_dict, _ = fa_obj.get_simulation_element()
    assert sim_dict["payables_ratio"] == pytest.approx(0.2)
    assert sim_dict["ccn_t"] == pytest.approx(0.2 * 1331 - 0.2 * 1064.8)


@pytest.mark.parametrize(
    "total_expense, expected",
    [(np.nan, 700.0), (0.0, 700.0), (900 * M, 900.0)],
)
def test_costs_total_expense_fallback(total_expense, expected):
    costs_obj = Costs(
        total_expense=total_expense,
        cost_of_revenue=500 * M,
        operating_expense=200 * M,
        interest_expense=50 * M,
    )
    assert costs_obj.total_expense == pytest.approx(expected)


def test_costs_fallback_with_missing_components():
    costs_obj = Costs(
        total_expense=np.nan,
        cost_of_revenue=np.nan,
        operating_expense=200 * M,
        interest_expense=50 * M,
    )
    assert costs_obj.total_expense == pytest.approx(200.0)


@pytest.mark.parametrize("r", [0.1, -0.05, 0.0, 0.3])
def test_montecarlo_log1p_drift_expected_revenue(r):
    sim_array = MonteCarloEngine(
        initial_value=1000.0,
        r=float(np.log1p(r)),
        q=0,
        sigma=0.25,
        dt=1,
        n_steps=3,
        n_paths=400_000,
    ).simulate()
    expected_array = 1000.0 * (1 + r) ** np.arange(1, 4)
    np.testing.assert_allclose(sim_array.mean(axis=0), expected_array, rtol=4e-3)


def test_compute_simulated_ev_id_run_ev_format():
    company_obj, _ = make_full_company()
    _, gw_mock_obj = run_simulated_ev(company_obj)
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    id_run_ev = gw_mock_obj.saved_ev_list[-1]["idRunEv"]
    assert len(id_run_ev) == 14 and id_run_ev.isdigit()
    from datetime import datetime as dt_cls

    parsed = dt_cls.strptime(id_run_ev, "%Y%m%d%H%M%S")
    assert abs((dt_cls.now() - parsed).total_seconds()) < 60
    assert all(row_dict["idRunEv"] == id_run_ev for row_dict in row_list)


def test_compute_simulated_ev_growth_with_negative_revenue():
    company_obj, _ = make_full_company(revenues_list=(1000.0, -5.0, 1210.0, 1331.0))
    result_dict, _ = run_simulated_ev(company_obj)
    assert result_dict["mean_ret_revenues"] == "10.0%"


def test_compute_simulated_ev_growth_no_valid_pair():
    """Only 2 valid years: historical EV skipped, simulated value still saved."""
    company_obj, _ = make_full_company(revenues_list=(0.0, 1100.0, 0.0, 1331.0))
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    assert result_dict["mean_ret_revenues"] == "0.0%"
    gw_mock_obj.save_data_simulation_ev_list.assert_not_called()
    gw_mock_obj.save_strategy_ev_info.assert_called_once()
    schemas.StocksSimulationEVCreate(**gw_mock_obj.saved_ev_list[-1])


def test_simulation_element_skips_non_finite_values():
    sim_dict, _ = make_fa(
        capex_list=[(2021, np.nan), (2022, 55.0), (2023, 60.5), (2024, 66.55)],
        depreciation_list=[(2021, 30.0), (2022, 35.0), (2023, 40.0), (2024, np.nan)],
    ).get_simulation_element()
    assert sim_dict["capex_ratio"] == pytest.approx(0.05)
    assert sim_dict["depreciation"] == pytest.approx(40.0)


#########################
#### Re-verification 2 ##
#########################
@pytest.mark.parametrize("last_revenue", [0.0, np.nan])
def test_simulation_element_revenue_t_skips_invalid_last_year(last_revenue):
    sim_dict, _ = make_fa(
        revenues_list=[
            (2021, 1000.0),
            (2022, 1100.0),
            (2023, 1210.0),
            (2024, last_revenue),
        ],
    ).get_simulation_element()
    assert sim_dict["revenue_t"] == pytest.approx(1210.0)
    # ratios still matched by year (2024 skipped)
    assert sim_dict["costs_ratio"] == pytest.approx(0.8)


def test_compute_simulated_ev_last_revenue_zero_does_not_collapse():
    """Real Company: a NaN revenue is stored as 0 by ``Revenues``."""
    company_obj, gateway_obj = make_full_company(
        revenues_list=(1000.0, 1100.0, 1210.0, np.nan),
        costs_list=(800.0, 880.0, 968.0, 1064.8),
    )
    assert gateway_obj.income_statement_list[-1].revenues.total_revenue == 0
    result_dict, _ = run_simulated_ev(company_obj)
    assert result_dict["revenueT"] == pytest.approx(1210.0)
    # growth: 1000->1100->1210 valid, 1210->0 skipped => 10%
    assert result_dict["mean_ret_revenues"] == "10.0%"

    #: Independent reference: paths start at 1210 with drift log1p(0.1)
    close_series = gateway_obj.prices_df["close"]
    sigma = close_series.pct_change().dropna().std() * np.sqrt(52)
    z_array = np.random.default_rng(DEFAULT_SEED).standard_normal((1000, 3))
    paths_array = 1210.0 * np.exp(
        np.cumsum((np.log1p(0.1) - sigma**2 / 2) + sigma * z_array, axis=1)
    )
    t = 0.24
    wacc = 0.117 * 2000 / 2300 + 0.045 * (1 - t) * 300 / 2300
    s_dict = {
        "costs_ratio": 0.8,
        "capex_ratio": 0.05,
        "credit_ratio": 0.2,
        "payables_ratio": result_dict["payablesRatio"],
        "ccn_t": result_dict["ccnT"],
        "depreciation": 50.0,
    }
    mean_ev = independent_ev(paths_array, s_dict, t, wacc).mean()
    assert mean_ev > 1000  # not collapsed
    assert result_dict["priceFromComputedEV"] == pytest.approx(
        round((mean_ev - 150) / 100, 2), abs=0.011
    )
    assert result_dict["priceFromComputedEV"] > 0


def test_latest_nwc_uses_latest_common_year():
    sim_dict, _ = make_fa(
        op_current_assets_list=[(2022, 220.0), (2023, 242.0), (2024, 266.2)],
        current_liabilities_list=[(2022, 176.0), (2023, 193.6), (2024, 0.0)],
    ).get_simulation_element()
    assert sim_dict["ccn_t"] == pytest.approx(242.0 - 193.6)
    sim_dict, _ = make_fa(
        op_current_assets_list=[(2022, 220.0), (2023, 242.0), (2024, np.nan)],
        current_liabilities_list=[(2022, 176.0), (2023, 193.6), (2024, 212.96)],
    ).get_simulation_element()
    assert sim_dict["ccn_t"] == pytest.approx(242.0 - 193.6)


def test_latest_nwc_fallback_without_common_year():
    assert FundamentalAnalysis._latest_nwc(
        [(2023, 100.0), (2024, 120.0)], [(2021, 50.0), (2022, 60.0)]
    ) == pytest.approx(120.0 - 60.0)
    assert FundamentalAnalysis._latest_nwc(
        [(2024, 120.0)], [(2024, 0.0)]
    ) == pytest.approx(120.0)
    assert FundamentalAnalysis._latest_nwc([], [(2024, 80.0)]) == pytest.approx(-80.0)
    assert FundamentalAnalysis._latest_nwc([], []) == 0.0
    sim_dict, _ = make_fa(
        op_current_assets_list=[(2023, 242.0), (2024, 266.2)],
        current_liabilities_list=[(2021, 160.0), (2022, 176.0)],
    ).get_simulation_element()
    assert sim_dict["ccn_t"] == pytest.approx(266.2 - 176.0)


def _schema_base_dict() -> dict:
    return {
        "userId": 1,
        "ticker": "T",
        "shortName": "T",
        "analysisDate": "2026-01-01T00:00:00",
        "firstDatePrice": date(2020, 1, 1),
        "firstPrice": 1.0,
        "lastDatePrice": date(2024, 1, 1),
        "lastPrice": 1.0,
        "wacc": 0.1,
        "revenueT": 1.0,
        "costsRatio": 0.8,
        "capexRatio": 0.05,
        "creditRatio": 0.2,
        "payablesRatio": 0.2,
        "ccnT": 1.0,
        "depreciation": 1.0,
        "enterpriseValue": 1.0,
        "sharesOutstanding": 1.0,
        "floatingShares": 1.0,
        "enterpriseToRevenue": 1.0,
        "priceYahooEV": 1.0,
        "priceFromComputedEV": 1.0,
        "strategyFromEV": "buy",
        "strategyFromPe": "x",
        "currency": "EUR",
    }


def test_schema_pe_empty_string_is_none_and_string_number_accepted():
    schema_obj = schemas.StocksSimulationEVCreate(
        **_schema_base_dict(), pe="", forwardPe=""
    )
    assert schema_obj.pe is None and schema_obj.forwardPe is None
    schema_obj = schemas.StocksSimulationEVCreate(
        **_schema_base_dict(), pe="12.5", forwardPe="12.5"
    )
    assert schema_obj.pe == 12.5 and schema_obj.forwardPe == 12.5
    assert isinstance(schema_obj.pe, float)


def test_schema_other_float_fields_map_empty_to_none():
    base_dict = _schema_base_dict()
    base_dict["wacc"] = ""
    base_dict["enterpriseValue"] = ""
    schema_obj = schemas.StocksSimulationEVCreate(**base_dict)
    assert schema_obj.wacc is None and schema_obj.enterpriseValue is None


#########################
#### Re-verification 3 ##
#########################
def _sim_dict_from_result(result_dict: dict) -> dict:
    return {
        "costs_ratio": result_dict["costsRatio"],
        "capex_ratio": result_dict["capexRatio"],
        "credit_ratio": result_dict["creditRatio"],
        "payables_ratio": result_dict["payablesRatio"],
        "ccn_t": result_dict["ccnT"],
        "depreciation": result_dict["depreciation"],
    }


@pytest.mark.parametrize(
    "revenues_tuple, expected_year_list, expected_rev_list, dep_list, ca_list, cl_list",
    [
        (
            (1000.0, 1100.0, 1210.0, np.nan),
            [2021, 2022, 2023],
            [1000.0, 1100.0, 1210.0],
            [30.0, 35.0, 40.0],
            [200.0, 220.0, 242.0],
            [160.0, 176.0, 193.6],
        ),
        (
            (1000.0, 0.0, 1210.0, 1331.0),
            [2021, 2023, 2024],
            [1000.0, 1210.0, 1331.0],
            [30.0, 40.0, 50.0],
            [200.0, 242.0, 266.2],
            [160.0, 193.6, 212.96],
        ),
    ],
)
def test_historical_ev_skips_invalid_revenue_years(
    revenues_tuple, expected_year_list, expected_rev_list, dep_list, ca_list, cl_list
):
    company_obj, _ = make_full_company(revenues_list=revenues_tuple)
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]

    assert [row_dict["year"] for row_dict in row_list] == expected_year_list
    np.testing.assert_allclose([r["revenues"] for r in row_list], expected_rev_list)
    #: balance-sheet fields looked up by the right year
    np.testing.assert_allclose([r["depreciation"] for r in row_list], dep_list)
    np.testing.assert_allclose([r["currentAssets"] for r in row_list], ca_list)
    np.testing.assert_allclose([r["currentLiabilities"] for r in row_list], cl_list)

    #: independent EV on the valid revenues only
    wacc = result_dict["wacc"]
    expected_ev = float(
        independent_ev(
            np.array(expected_rev_list), _sim_dict_from_result(result_dict), 0.24, wacc
        )[0]
    )
    for row_dict in row_list:
        assert row_dict["ev"] == pytest.approx(expected_ev)
        assert row_dict["stockPrice"] == pytest.approx((expected_ev - 150) / 100)
        assert row_dict["wacc"] == pytest.approx(wacc)
    #: no collapse: the TV uses the latest valid NOPAT
    last_nopat = expected_rev_list[-1] * (1 - result_dict["costsRatio"]) * (1 - 0.24)
    tv_pv = last_nopat / wacc / (1 + wacc) ** 3
    assert expected_ev > tv_pv * 0.5
    assert row_list[-1]["fcf"] != 0
    assert row_list[0]["stockPrice"] > 5


def test_historical_ev_hand_computed_after_filter():
    """Explicit check of the per-year detail on the filtered years."""
    company_obj, _ = make_full_company(revenues_list=(1000.0, 1100.0, 1210.0, np.nan))
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    s_dict = _sim_dict_from_result(result_dict)
    for row_dict, rev in zip(row_list, [1000.0, 1100.0, 1210.0], strict=True):
        assert row_dict["costs"] == pytest.approx(s_dict["costs_ratio"] * rev)
        assert row_dict["ebit"] == pytest.approx(rev * (1 - s_dict["costs_ratio"]))
        assert row_dict["capex"] == pytest.approx(s_dict["capex_ratio"] * rev)


#########################
#### Re-verification 4 ##
#########################
def test_historical_ev_excludes_negative_revenue():
    company_obj, _ = make_full_company(revenues_list=(1000.0, -5.0, 1210.0, 1331.0))
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert [row_dict["year"] for row_dict in row_list] == [2021, 2023, 2024]
    np.testing.assert_allclose(
        [row_dict["revenues"] for row_dict in row_list], [1000.0, 1210.0, 1331.0]
    )
    np.testing.assert_allclose(
        [row_dict["depreciation"] for row_dict in row_list], [30.0, 40.0, 50.0]
    )
    expected_ev = float(
        independent_ev(
            np.array([1000.0, 1210.0, 1331.0]),
            _sim_dict_from_result(result_dict),
            0.24,
            result_dict["wacc"],
        )[0]
    )
    assert row_list[0]["ev"] == pytest.approx(expected_ev)
    assert result_dict["mean_ret_revenues"] == "10.0%"


def test_historical_ev_two_valid_years_skipped_summary_saved():
    company_obj, gateway_obj = make_full_company(
        revenues_list=(0.0, np.nan, 1210.0, 1331.0)
    )
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    gw_mock_obj.save_data_simulation_ev_list.assert_not_called()
    gw_mock_obj.save_strategy_ev_info.assert_called_once()
    saved_dict = gw_mock_obj.saved_ev_list[-1]
    schema_obj = schemas.StocksSimulationEVCreate(**saved_dict)
    assert schema_obj.ticker == "TST.MI"
    assert len(saved_dict["idRunEv"]) == 14
    assert result_dict["revenueT"] == pytest.approx(1331.0)
    assert result_dict["mean_ret_revenues"] == "10.0%"

    #: simulated fair value still matches the independent reference
    close_series = gateway_obj.prices_df["close"]
    sigma = close_series.pct_change().dropna().std() * np.sqrt(52)
    z_array = np.random.default_rng(DEFAULT_SEED).standard_normal((1000, 3))
    paths_array = 1331.0 * np.exp(
        np.cumsum((np.log1p(0.1) - sigma**2 / 2) + sigma * z_array, axis=1)
    )
    mean_ev = independent_ev(
        paths_array, _sim_dict_from_result(result_dict), 0.24, result_dict["wacc"]
    ).mean()
    assert result_dict["priceFromComputedEV"] == pytest.approx(
        round((mean_ev - 150) / 100, 2), abs=0.011
    )
    assert result_dict["priceFromComputedEV"] > 0


def test_historical_ev_three_valid_years_saved():
    company_obj, _ = make_full_company(revenues_list=(0.0, 1100.0, 1210.0, 1331.0))
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    gw_mock_obj.save_data_simulation_ev_list.assert_called_once()
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert [row_dict["year"] for row_dict in row_list] == [2022, 2023, 2024]
    np.testing.assert_allclose(
        [row_dict["currentAssets"] for row_dict in row_list], [220.0, 242.0, 266.2]
    )
    expected_ev = float(
        independent_ev(
            np.array([1100.0, 1210.0, 1331.0]),
            _sim_dict_from_result(result_dict),
            0.24,
            result_dict["wacc"],
        )[0]
    )
    assert all(row_dict["ev"] == pytest.approx(expected_ev) for row_dict in row_list)
    gw_mock_obj.save_strategy_ev_info.assert_called_once()


#########################
#### Re-verification 5 ##
#########################
def test_simulation_element_negative_last_revenue_excluded():
    sim_dict, _ = make_fa(
        revenues_list=[(2021, 1000.0), (2022, 1100.0), (2023, 1210.0), (2024, -50.0)],
        costs_list=[(2021, 800.0), (2022, 880.0), (2023, 968.0), (2024, 1064.8)],
    ).get_simulation_element()
    assert sim_dict["revenue_t"] == pytest.approx(1210.0)
    #: 2024 skipped: (800/1000 + 880/1100 + 968/1210) / 3 = 0.8
    assert sim_dict["costs_ratio"] == pytest.approx(0.8)
    assert sim_dict["capex_ratio"] == pytest.approx(0.05)
    assert sim_dict["credit_ratio"] == pytest.approx(0.2)


def test_mean_ratio_skips_non_positive_denominator():
    assert FundamentalAnalysis._mean_ratio(
        [(2021, 10.0), (2022, 30.0), (2023, 5.0)],
        [(2021, 100.0), (2022, -100.0), (2023, 0.0)],
    ) == pytest.approx(0.1)
    assert FundamentalAnalysis._mean_ratio([(2021, 10.0)], [(2021, -5.0)]) == 0.0
    assert FundamentalAnalysis._mean_ratio([(2021, 10.0)], [(2021, np.nan)]) == 0.0


def test_payables_ratio_skips_negative_cost():
    sim_dict, _ = make_fa(
        costs_list=[(2021, 800.0), (2022, 880.0), (2023, 968.0), (2024, -100.0)],
    ).get_simulation_element()
    #: 2024 skipped: 160/800, 176/880, 193.6/968 = 0.2
    assert sim_dict["payables_ratio"] == pytest.approx(0.2)


def test_compute_simulated_ev_negative_last_revenue_end_to_end():
    company_obj, gateway_obj = make_full_company(
        revenues_list=(1000.0, 1100.0, 1210.0, -50.0)
    )
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    assert result_dict["revenueT"] == pytest.approx(1210.0)
    assert result_dict["costsRatio"] == pytest.approx(0.8)
    assert result_dict["mean_ret_revenues"] == "10.0%"

    close_series = gateway_obj.prices_df["close"]
    sigma = close_series.pct_change().dropna().std() * np.sqrt(52)
    z_array = np.random.default_rng(DEFAULT_SEED).standard_normal((1000, 3))
    paths_array = 1210.0 * np.exp(
        np.cumsum((np.log1p(0.1) - sigma**2 / 2) + sigma * z_array, axis=1)
    )
    mean_ev = independent_ev(
        paths_array, _sim_dict_from_result(result_dict), 0.24, result_dict["wacc"]
    ).mean()
    assert result_dict["priceFromComputedEV"] == pytest.approx(
        round((mean_ev - 150) / 100, 2), abs=0.011
    )
    assert result_dict["priceFromComputedEV"] > 0

    #: historical rows: only the 3 positive years
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert [row_dict["year"] for row_dict in row_list] == [2021, 2022, 2023]
