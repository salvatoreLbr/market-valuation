"""Income statement fallback columns (Yahoo, December 2026).

Yahoo no longer returns ``TotalRevenue`` (and often
``DepreciationIncomeStatement``): the adapter fills them from
``OperatingRevenue`` and from ``DepreciationAndAmortizationInIncomeStatement``
/ ``ReconciledDepreciation``.

Offline: ``_fetch_statement`` is monkeypatched with synthetic DataFrames shaped
like Yahoo's current output; the TTL cache is cleared around every test. The
only network test is marked ``integration``.
"""

import numpy as np
import pandas as pd
import pytest

from market_valuation.company import Company
from market_valuation.info_provider import get_info_yahoo as gy
from market_valuation.info_provider.cache import clear_all_caches
from market_valuation.single_name.analysis_functions import (
    FundamentalAnalysis,
    compute_ev,
)
from tests.test_single_name.test_dcf_fair_value import (
    make_debt_cost_df,
    make_erp_df,
    make_full_company,
    run_simulated_ev,
)

M = 1e6
NAN = float("nan")


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_all_caches()
    yield
    clear_all_caches()


#########################
#### fill_fallback_columns
#########################
def test_fill_target_absent_source_present():
    input_df = pd.DataFrame({"src": [1.0, 2.0]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert out_df["tgt"].tolist() == [1.0, 2.0]
    assert out_df["src"].tolist() == [1.0, 2.0]


def test_fill_target_partial_nan_row_by_row():
    input_df = pd.DataFrame({"tgt": [10.0, NAN, 30.0, NAN], "src": [1, 2, 3, NAN]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    np.testing.assert_array_equal(out_df["tgt"].to_numpy(), [10.0, 2.0, 30.0, NAN])


def test_fill_target_complete_source_ignored():
    input_df = pd.DataFrame({"tgt": [10.0, 20.0], "src": [1.0, 2.0]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert out_df["tgt"].tolist() == [10.0, 20.0]


def test_fill_several_sources_in_order():
    input_df = pd.DataFrame(
        {
            "first": [NAN, 5.0, NAN],
            "second": [7.0, 8.0, NAN],
        }
    )
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["first", "second"]})
    #: row 0: first NaN -> second; row 1: first wins; row 2: none -> NaN
    np.testing.assert_array_equal(out_df["tgt"].to_numpy(), [7.0, 5.0, NAN])


def test_fill_missing_first_source_column_uses_second():
    input_df = pd.DataFrame({"second": [7.0, 8.0]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["first", "second"]})
    assert out_df["tgt"].tolist() == [7.0, 8.0]


def test_fill_no_source_present_no_column_created():
    input_df = pd.DataFrame({"other": [1.0, 2.0]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert "tgt" not in out_df.columns
    pd.testing.assert_frame_equal(out_df, input_df)


def test_fill_all_nan_source_no_column_created():
    input_df = pd.DataFrame({"src": [NAN, NAN]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert "tgt" not in out_df.columns


def test_fill_existing_all_nan_target_kept():
    input_df = pd.DataFrame({"tgt": [NAN, NAN]})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert "tgt" in out_df.columns
    assert out_df["tgt"].isna().all()


def test_fill_empty_dataframe():
    input_df = pd.DataFrame({"src": pd.Series([], dtype=float)})
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert len(out_df) == 0
    assert "tgt" not in out_df.columns


def test_fill_does_not_mutate_input():
    input_df = pd.DataFrame({"tgt": [NAN, 2.0], "src": [1.0, 9.0]})
    snapshot_df = input_df.copy()
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"], "new": ["src"]})
    pd.testing.assert_frame_equal(input_df, snapshot_df)
    assert out_df is not input_df
    assert "new" in out_df.columns and "new" not in input_df.columns


def test_fill_non_default_index_aligned():
    input_df = pd.DataFrame({"tgt": [NAN, 2.0], "src": [1.0, 9.0]}, index=[10, 20])
    out_df = gy.fill_fallback_columns(input_df, {"tgt": ["src"]})
    assert out_df.loc[10, "tgt"] == 1.0 and out_df.loc[20, "tgt"] == 2.0


def test_income_statement_fallback_dict_content():
    assert gy.INCOME_STATEMENT_FALLBACK_DICT == {
        "TotalRevenue": ["OperatingRevenue"],
        "DepreciationIncomeStatement": [
            "DepreciationAndAmortizationInIncomeStatement",
            "ReconciledDepreciation",
        ],
    }


#########################
#### Adapter ############
#########################
YEARS_LIST = [2021, 2022, 2023, 2024]
REVENUE_LIST = [1000.0, 1100.0, 1210.0, 1331.0]
EXPENSE_LIST = [800.0, 880.0, 968.0, 1064.8]
DEPRECIATION_LIST = [30.0, 35.0, 40.0, 50.0]


def yahoo_income_df(extra_column_dict: dict | None = None) -> pd.DataFrame:
    """Current Yahoo income statement: no TotalRevenue, raw units, one TTM row.

    ``extra_column_dict`` maps column -> list of 4 yearly values (millions),
    the TTM row gets 9999 so its leakage is visible.
    """
    row_list = []
    for idx, year in enumerate(YEARS_LIST):
        row_list.append(
            {
                "symbol": "TST.MI",
                "asOfDate": pd.Timestamp(year, 12, 31),
                "periodType": "12M",
                "currencyCode": "EUR",
                "OperatingRevenue": REVENUE_LIST[idx] * M,
                "TotalExpenses": EXPENSE_LIST[idx] * M,
                "CostOfRevenue": 0.6 * REVENUE_LIST[idx] * M,
                "ReconciledDepreciation": DEPRECIATION_LIST[idx] * M,
                "EBIT": (REVENUE_LIST[idx] - EXPENSE_LIST[idx]) * M,
                "NetIncome": 0.7 * (REVENUE_LIST[idx] - EXPENSE_LIST[idx]) * M,
                "BasicAverageShares": 100 * M,
            }
        )
    ttm_dict = {
        key: (9999 * M if isinstance(value, float) else value)
        for key, value in row_list[-1].items()
    }
    ttm_dict.update(periodType="TTM", asOfDate=pd.Timestamp(2025, 6, 30))
    row_list.append(ttm_dict)
    statement_df = pd.DataFrame(row_list)
    for col_name, value_list in (extra_column_dict or {}).items():
        statement_df[col_name] = [v * M for v in value_list] + [9999 * M]
    return statement_df.set_index("symbol")


@pytest.fixture
def fetch_payload(monkeypatch):
    """Patch ``_fetch_statement``: set ``payload_dict['df']`` in the test."""
    payload_dict = {"df": yahoo_income_df(), "call_list": []}

    def fake_fetch_statement(ticker, kind, **kwargs):
        payload_dict["call_list"].append((ticker, kind, kwargs))
        assert kind == "income_statement"
        return payload_dict["df"].copy()

    monkeypatch.setattr(gy, "_fetch_statement", fake_fetch_statement)
    return payload_dict


def make_company() -> Company:
    return Company(gateway=gy.YahooQueryAdapter(), ticker="TST.MI")


def test_adapter_revenues_from_operating_revenue(fetch_payload):
    company_obj = make_company()
    assert company_obj.get_revenues() == [
        (y, pytest.approx(r)) for y, r in zip(YEARS_LIST, REVENUE_LIST)
    ]
    assert fetch_payload["call_list"][0][:2] == ("TST.MI", "income_statement")


def test_adapter_depreciation_from_reconciled(fetch_payload):
    assert make_company().get_depreciation() == [
        (y, pytest.approx(d)) for y, d in zip(YEARS_LIST, DEPRECIATION_LIST)
    ]


def test_adapter_costs_and_other_voices(fetch_payload):
    company_obj = make_company()
    assert company_obj.get_costs() == [
        (y, pytest.approx(c)) for y, c in zip(YEARS_LIST, EXPENSE_LIST)
    ]
    stmt_dict = {obj.year: obj for obj in company_obj.get_income_statement("TST.MI")}
    assert stmt_dict[2024].ebit == pytest.approx(1331.0 - 1064.8)
    assert stmt_dict[2024].basic_avg_shares == pytest.approx(100.0)
    assert stmt_dict[2024].costs.cost_of_revenue == pytest.approx(0.6 * 1331.0)


def test_adapter_ttm_excluded(fetch_payload):
    stmt_list = make_company().get_income_statement("TST.MI")
    assert sorted(obj.year for obj in stmt_list) == YEARS_LIST
    assert all(obj.revenues.total_revenue < 9999 for obj in stmt_list)
    assert all(obj.costs.depreciation < 9999 for obj in stmt_list)


def test_adapter_total_revenue_wins(fetch_payload):
    total_list = [2000.0, 2100.0, NAN, 2300.0]
    fetch_payload["df"] = yahoo_income_df({"TotalRevenue": total_list})
    #: NaN TotalRevenue in 2023 falls back to OperatingRevenue row by row
    assert make_company().get_revenues() == [
        (2021, pytest.approx(2000.0)),
        (2022, pytest.approx(2100.0)),
        (2023, pytest.approx(1210.0)),
        (2024, pytest.approx(2300.0)),
    ]


def test_adapter_depreciation_income_statement_wins(fetch_payload):
    fetch_payload["df"] = yahoo_income_df(
        {
            "DepreciationIncomeStatement": [1.0, NAN, 3.0, 4.0],
            "DepreciationAndAmortizationInIncomeStatement": [11.0, 12.0, NAN, 14.0],
        }
    )
    assert make_company().get_depreciation() == [
        (2021, pytest.approx(1.0)),
        (2022, pytest.approx(12.0)),  #: D&A in income statement
        (2023, pytest.approx(3.0)),
        (2024, pytest.approx(4.0)),
    ]


def test_adapter_da_in_income_statement_before_reconciled(fetch_payload):
    fetch_payload["df"] = yahoo_income_df(
        {"DepreciationAndAmortizationInIncomeStatement": [11.0, 12.0, NAN, 14.0]}
    )
    assert make_company().get_depreciation() == [
        (2021, pytest.approx(11.0)),
        (2022, pytest.approx(12.0)),
        (2023, pytest.approx(40.0)),  #: reconciled D&A
        (2024, pytest.approx(14.0)),
    ]


def test_adapter_no_revenue_column_gives_zero(fetch_payload):
    """Neither TotalRevenue nor OperatingRevenue: revenues default to 0."""
    fetch_payload["df"] = yahoo_income_df().drop(columns="OperatingRevenue")
    assert [r for _, r in make_company().get_revenues()] == [0.0] * 4


def test_adapter_other_currency_rows_ignored(fetch_payload):
    eur_df = yahoo_income_df()
    usd_df = eur_df.copy()
    usd_df["currencyCode"] = "USD"
    usd_df["OperatingRevenue"] = 1.0
    fetch_payload["df"] = pd.concat([eur_df, usd_df])
    assert [r for _, r in make_company().get_revenues()] == pytest.approx(REVENUE_LIST)


#########################
#### End to end #########
#########################
def make_yahoo_company():
    """Company from test_dcf_fair_value whose income statement goes through
    the real Yahoo adapter (with ``_fetch_statement`` patched)."""
    company_obj, gateway_obj = make_full_company()
    gateway_obj.get_income_statement = gy.YahooQueryAdapter().get_income_statement
    return company_obj, gateway_obj


def test_simulation_element_from_yahoo_shape(fetch_payload):
    company_obj, _ = make_yahoo_company()
    fa_obj = FundamentalAnalysis(
        erp_crp_tx_df=make_erp_df(),
        debt_cost_df=make_debt_cost_df(),
        company=company_obj,
    )
    sim_dict, _ = fa_obj.get_simulation_element()
    assert sim_dict["revenue_t"] == pytest.approx(1331.0)
    assert sim_dict["revenue_t"] > 0
    assert sim_dict["costs_ratio"] == pytest.approx(0.8)
    assert sim_dict["depreciation"] == pytest.approx(50.0)
    assert sim_dict["capex_ratio"] == pytest.approx(0.05)

    wacc = 0.09
    revenue_path_array = sim_dict["revenue_t"] * 1.05 ** np.arange(1, 4)
    ev, _ = compute_ev(sim_dict, 0.24, wacc, revenue_path_array)
    net_debt = company_obj.get_net_debt()[-1][1]
    price = (ev - net_debt) / 100
    assert ev > 0
    assert price > 0


def test_compute_simulated_ev_positive_price_from_yahoo_shape(fetch_payload):
    company_obj, _ = make_yahoo_company()
    result_dict, gw_mock_obj = run_simulated_ev(company_obj)
    assert result_dict["revenueT"] == pytest.approx(1331.0)
    assert result_dict["costsRatio"] == pytest.approx(0.8)
    assert result_dict["depreciation"] == pytest.approx(50.0)
    assert result_dict["priceFromComputedEV"] > 0
    row_list = gw_mock_obj.save_data_simulation_ev_list.call_args.args[0]
    assert [row["year"] for row in row_list] == YEARS_LIST
    assert all(row["stockPrice"] > 0 for row in row_list)


def test_compute_simulated_ev_same_as_total_revenue_shape(fetch_payload):
    """Yahoo shape through the adapter == hand-built TotalRevenue objects."""
    reference_obj, _ = make_full_company()
    reference_dict, _ = run_simulated_ev(reference_obj)
    company_obj, _ = make_yahoo_company()
    result_dict, _ = run_simulated_ev(company_obj)
    for key in ("revenueT", "costsRatio", "depreciation", "priceFromComputedEV"):
        assert result_dict[key] == pytest.approx(reference_dict[key]), key


#########################
#### Integration ########
#########################
@pytest.mark.integration
def test_eni_revenues_positive_real_yahoo():
    company_obj = Company(gateway=gy.YahooQueryAdapter(), ticker="ENI.MI")
    revenues_list = company_obj.get_revenues()
    positive_list = [r for _, r in revenues_list if r > 0]
    assert len(positive_list) >= 3, revenues_list
    depreciation_list = company_obj.get_depreciation()
    assert any(d > 0 for _, d in depreciation_list), depreciation_list
