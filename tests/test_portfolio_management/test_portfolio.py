from datetime import datetime

from pytest import approx

from market_valuation.portfolio_management.portfolio import Instrument, Portfolio


def test_portfolio_class():
    # Initialize class
    portfolio_class = Portfolio(id=1, portfolio_name="Test")
    inst_class_2 = Instrument(id=2, ticker="Test_2", name="FakeTitolo_2")
    inst_class_3 = Instrument(id=3, ticker="Test_3", name="FakeTitolo_3")
    portfolio_class.add_instrument(inst_class_2)
    portfolio_class.add_instrument(inst_class_3)

    # Set operation dict
    operations = {
        2: {
            datetime(year=2021, month=9, day=1).date(): {
                "amount": 100,
                "price": 44.50,
                "buy_sell": "buy",
            },
            datetime(year=2021, month=9, day=3).date(): {
                "amount": 50,
                "price": 44.70,
                "buy_sell": "sell",
            },
            datetime(year=2021, month=9, day=6).date(): {
                "amount": 20,
                "price": 44.50,
                "buy_sell": "buy",
            },
            datetime(year=2021, month=9, day=7).date(): {
                "amount": 20,
                "price": 44.20,
                "buy_sell": "sell",
            },
        },
        3: {
            datetime(year=2021, month=9, day=1).date(): {
                "amount": 100,
                "price": 52,
                "buy_sell": "buy",
            },
            datetime(year=2021, month=9, day=2).date(): {
                "amount": 50,
                "price": 51,
                "buy_sell": "buy",
            },
            datetime(year=2021, month=9, day=5).date(): {
                "amount": 40,
                "price": 32,
                "buy_sell": "sell",
            },
            datetime(year=2021, month=9, day=7).date(): {
                "amount": 30,
                "price": 44,
                "buy_sell": "sell",
            },
        },
    }

    # Set instrument dict
    instruments_prices = {
        2: {
            datetime(year=2021, month=9, day=1).date(): 44.35,
            datetime(year=2021, month=9, day=2).date(): 44.77,
            datetime(year=2021, month=9, day=3).date(): 44.48,
            datetime(year=2021, month=9, day=6).date(): 44.52,
            datetime(year=2021, month=9, day=7).date(): 44.32,
        },
        3: {
            datetime(year=2021, month=9, day=1).date(): 55,
            datetime(year=2021, month=9, day=2).date(): 50,
            datetime(year=2021, month=9, day=3).date(): 43,
            datetime(year=2021, month=9, day=4).date(): 39,
            datetime(year=2021, month=9, day=5).date(): 30,
            datetime(year=2021, month=9, day=6).date(): 40,
            datetime(year=2021, month=9, day=7).date(): 45,
        },
    }

    _, norm_series, weight_dict = portfolio_class.compute_performance(
        operations, instruments_prices
    )
    #: Last day, from the ledger (sale proceeds stay in cash and fund later buys):
    # value = (30 * 44.32 + 3115.4) + (80 * 45 + 2600) = 4445 + 6200
    # invested = 100 * 44.5 + (100 * 52 + 50 * 51) = 4450 + 7750
    assert norm_series.norm_series_perf_strategy.iloc[-1] == approx(
        100 * (4445 + 6200) / (4450 + 7750)
    )
    #: Weights of instruments and cash sum to 1 on the last day
    last_date = datetime(year=2021, month=9, day=7).date()
    assert sum(weight[last_date] for weight in weight_dict.values()) == approx(1)
