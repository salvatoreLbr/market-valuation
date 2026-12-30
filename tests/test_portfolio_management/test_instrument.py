from datetime import datetime

from pytest import approx

from market_valuation.portfolio_management.instrument import Instrument


def test_instrument_class():
    # Initialize class
    inst_class = Instrument(id=1, ticker="prova", name="FakeTitolo")
    # Set operation dict
    operation = {
        datetime(year=2021, month=9, day=1).date(): {
            "amount": 100,
            "price": 41,
            "buy_sell": "buy",
        },
        datetime(year=2021, month=9, day=3).date(): {
            "amount": 50,
            "price": 48,
            "buy_sell": "sell",
        },
        datetime(year=2021, month=9, day=5).date(): {
            "amount": 20,
            "price": 36,
            "buy_sell": "buy",
        },
        datetime(year=2021, month=9, day=7).date(): {
            "amount": 30,
            "price": 44,
            "buy_sell": "sell",
        },
    }
    # Set instrument dict
    instrument_prices = {
        datetime(year=2021, month=9, day=1).date(): 41,
        datetime(year=2021, month=9, day=2).date(): 45,
        datetime(year=2021, month=9, day=3).date(): 50,
        datetime(year=2021, month=9, day=4).date(): 40,
        datetime(year=2021, month=9, day=5).date(): 35,
        datetime(year=2021, month=9, day=6).date(): 40,
        datetime(year=2021, month=9, day=7).date(): 45,
        datetime(year=2021, month=9, day=8).date(): 45,
    }
    inst_class.compute_values_and_performances(operation, instrument_prices)
    assert inst_class.performance[datetime(year=2021, month=9, day=7).date()][
        "performance_strategy"
    ] == approx(4800 / 4100 - 1)

    # Initialize class
    inst_class = Instrument(id=1, ticker="prova", name="FakeTitolo")
    # Set operation dict
    operation = {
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
    }
    # Set instrument dict
    instrument_prices = {
        datetime(year=2021, month=9, day=1).date(): 55,
        datetime(year=2021, month=9, day=2).date(): 50,
        datetime(year=2021, month=9, day=3).date(): 43,
        datetime(year=2021, month=9, day=4).date(): 39,
        datetime(year=2021, month=9, day=5).date(): 30,
        datetime(year=2021, month=9, day=6).date(): 40,
        datetime(year=2021, month=9, day=7).date(): 45,
    }
    inst_class.compute_values_and_performances(operation, instrument_prices)
    assert inst_class.performance[datetime(year=2021, month=9, day=7).date()][
        "performance_strategy"
    ] == approx(6200 / 7750 - 1)
