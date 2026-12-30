"""Out-of-sample results on the market table and on the two detail pages."""

from datetime import date

import pytest

from .conftest import seed_ev, seed_ew, seed_full, seed_ret, seed_rsi_mfi, seed_trades

START_DATE = date(2024, 3, 4)
#: tab order of the detail pages -> (strategy, buy & hold, closed trades)
METRIC_DICT = {
    "MFI": ("-4.32%", "25.0%", "2"),
    "RSI": ("12.35%", "25.0%", "7"),
    "RET": ("0.0%", "26.0%", "0"),
    "EW": ("31.0%", "27.0%", "1"),
}
NOT_AVAILABLE = "Non disponibile: usa 'Ricalcola parametri' per calcolarla"
DETAIL_LIST = [("0_stock", "AAA"), ("0_equity_index", "^GSPC")]


def _seed_out_of_sample(ticker: str) -> None:
    seed_rsi_mfi(
        ticker,
        oosStartDate=START_DATE,
        retBuyHoldOOS=0.25,
        retStrategyOOSRSI=0.12345678,
        nTradeOOSRSI=7,
        retStrategyOOSMFI=-0.0432,
        nTradeOOSMFI=2,
    )
    seed_ret(
        ticker,
        oosStartDate=START_DATE,
        retBuyHoldOOS=0.26,
        retStrategyOOSRET=0.0,
        nTradeOOSRET=0,
    )
    seed_ew(
        ticker,
        oosStartDate=START_DATE,
        retBuyHoldOOS=0.27,
        retStrategyOOSEW=0.31,
        nTradeOOSEW=1,
    )
    seed_trades(ticker)


def _oos_metric_list(app_obj) -> list[tuple]:
    """(strategy, buy & hold, closed trades) in page order."""
    value_dict = {
        label: [m.value for m in app_obj.metric if m.label == label]
        for label in ("Strategia", "Buy & Hold", "Trade chiusi")
    }
    return list(zip(*value_dict.values(), strict=True))


def _title_count(app_obj) -> int:
    return sum(m.value == "###### Verifica fuori campione" for m in app_obj.markdown)


@pytest.mark.parametrize(("page", "ticker"), DETAIL_LIST)
def test_detail_shows_out_of_sample(open_page, page, ticker):
    if page == "0_stock":
        seed_ev(ticker)
    _seed_out_of_sample(ticker)
    app_obj = open_page(page, user_id=1, stock_detail=ticker)
    assert not app_obj.exception
    assert _title_count(app_obj) == 4
    assert _oos_metric_list(app_obj) == list(METRIC_DICT.values())
    caption_list = [c.value for c in app_obj.caption if "Dal " in c.value]
    assert len(caption_list) == 4
    assert all("Dal 2024-03-04:" in caption for caption in caption_list)
    assert NOT_AVAILABLE not in [m.value for m in app_obj.markdown]


@pytest.mark.parametrize(("page", "ticker"), DETAIL_LIST)
def test_detail_of_old_analysis(open_page, page, ticker):
    seed_full(ticker, fair_value=page == "0_stock")
    #: the results of another ticker are not shown here
    _seed_out_of_sample("OTHER")
    app_obj = open_page(page, user_id=1, stock_detail=ticker)
    assert not app_obj.exception
    assert _title_count(app_obj) == 4
    assert _oos_metric_list(app_obj) == []
    assert [m.value for m in app_obj.markdown].count(NOT_AVAILABLE) == 4


@pytest.mark.parametrize(("page", "ticker"), DETAIL_LIST)
def test_detail_with_start_date_only(open_page, page, ticker):
    """Update on a history that ends before the saved split."""
    seed_ev(ticker)
    for seed_function in (seed_rsi_mfi, seed_ret, seed_ew):
        seed_function(ticker, oosStartDate=START_DATE)
    seed_trades(ticker)
    app_obj = open_page(page, user_id=1, stock_detail=ticker)
    assert not app_obj.exception
    assert _oos_metric_list(app_obj) == []
    assert [m.value for m in app_obj.markdown].count(NOT_AVAILABLE) == 4
    app_obj = open_page("2_market")
    assert not app_obj.exception


def test_detail_without_fair_value(open_page):
    """ETF: only the technical strategies."""
    _seed_out_of_sample("ETF.MI")
    app_obj = open_page("0_stock", user_id=1, stock_detail="ETF.MI")
    assert not app_obj.exception
    assert _oos_metric_list(app_obj) == list(METRIC_DICT.values())


def test_market_columns(open_page):
    seed_ev("AAA")
    _seed_out_of_sample("AAA")
    seed_full("OLD")
    app_obj = open_page("2_market")
    assert not app_obj.exception
    market_df = next(
        d.value for d in app_obj.dataframe if "Prezzo Fair Value" in d.value.columns
    ).set_index("Ticker")
    for indicator, value_tuple in METRIC_DICT.items():
        name = f"Rendimento fuori campione {indicator}"
        assert market_df.loc["AAA", name] == value_tuple[0]
        assert market_df[name].isna()["OLD"]


def test_market_with_no_out_of_sample_at_all(open_page):
    seed_full("OLD")
    app_obj = open_page("2_market")
    assert not app_obj.exception
