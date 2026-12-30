from datetime import date, timedelta


class Instrument:
    def __init__(self, id: int, ticker: str, name: str) -> None:
        self.id = id
        self.ticker = ticker
        self.name = name
        self.operation = dict()
        self.delta_amount = dict()
        self.perc = dict()
        self.amount = dict()
        self.prices = dict()  # buy/sell price for instrument/cash
        self.accounting_price = dict()  # average price for instrument and cash
        self.invested_capital = dict()  # invested capital in each day
        self.returns = dict()  # periodic returns
        self.capitalization_factor = dict()  # capitalization returns factors
        self.capitalization_factor_strategy = (
            dict()
        )  # capitalization returns factors for strategy analysis
        self.instrument_cash_value = dict()  # instrument and cash value for each days
        self.init_ctrv_instrument = dict()  # initial ctrv instrument
        self.performance = dict()  # performance about instrument portfolio and performance about strategy portfolio instrument
        self.inst_amount = 0
        self.cash_amount = 0
        self.capital = 0
        self.last_buy_price = 0
        self.last_trading_price = 0

    def insert_operation(self, operation: dict[date, dict[str, int | float | str]]):
        """Given a dict with date and operation's informations update self.operation."""
        for key, value in operation.items():
            if value["buy_sell"] == "buy":
                amount_b_s = value["amount"]
            elif value["buy_sell"] == "sell":
                amount_b_s = -value["amount"]

            if key not in self.operation.keys():
                self.operation[key] = {}
            self.operation[key].update(
                {
                    "amount": value["amount"],
                    "price": value["price"],
                    "buy_sell": value["buy_sell"],
                    "amount_b_s": amount_b_s,
                }
            )

    def create_calendar_event(self, instrument_prices: dict[date, float]):
        """Given self.operation get a list with each date from the beginning event to the final."""
        event_date = instrument_prices.keys()
        if len(event_date) > 0:
            max_event_date = max(event_date)
            min_event_date = min(event_date)
            delta_time = max_event_date - min_event_date
            return [
                min_event_date + timedelta(days=x) for x in range(delta_time.days + 1)
            ]
        else:
            return []

    def update_amount_position(self, instrument_prices: dict[date, float]):
        """Given a calendar event and a operation dictionary get delta_amount dict and compute
        amount and percentage dict.

        This function will update:
        - self.delta_amount
        - self.amount
        - self.perc
        based on self.operation.
        """
        calendar_event = self.create_calendar_event(instrument_prices)
        if len(calendar_event) > 0:
            for date_trade in calendar_event:
                # Check if date is in self.operation dict
                if date_trade in self.operation.keys():
                    self.last_trading_price = self.operation[date_trade]["price"]
                    # Compute amount in instrument and cash, and update invested capital
                    if self.operation[date_trade]["buy_sell"] == "buy":
                        # In a buy operation we increase/decrease amount in instrument/cash
                        self.last_buy_price = self.operation[date_trade]["price"]
                        if self.cash_amount == 0:
                            self.capital += (
                                self.operation[date_trade]["amount"]
                                * self.operation[date_trade]["price"]
                            )
                            delta_cash_amount = 0
                        elif (
                            self.cash_amount - self.operation[date_trade]["amount"] < 0
                        ) & (self.cash_amount > 0):
                            self.capital += (
                                -(
                                    self.cash_amount
                                    - self.operation[date_trade]["amount"]
                                )
                                * self.operation[date_trade]["price"]
                            )
                            delta_cash_amount = -self.cash_amount
                        else:
                            delta_cash_amount = -self.operation[date_trade][
                                "amount_b_s"
                            ]
                        delta_inst_amount = self.operation[date_trade]["amount_b_s"]
                    elif self.operation[date_trade]["buy_sell"] == "sell":
                        # In a sell operation we decrease/increase amount in instrument/cash
                        if self.operation[date_trade]["amount"] > self.inst_amount:
                            raise Exception(
                                "!!!ERROR: We are sold more instrument pz than what we have!"
                            )
                        delta_inst_amount = self.operation[date_trade]["amount_b_s"]
                        delta_cash_amount = -self.operation[date_trade]["amount_b_s"]
                    else:
                        raise Exception("!!! Operation not valid in self.operation")
                else:
                    # There aren't operation for this date
                    delta_inst_amount = 0
                    delta_cash_amount = 0

                self.inst_amount += delta_inst_amount
                self.cash_amount += delta_cash_amount
                # Update delta_amount dict
                if date_trade not in self.delta_amount.keys():
                    self.delta_amount[date_trade] = {}
                self.delta_amount[date_trade].update(
                    {
                        "instrument": delta_inst_amount,
                        "cash": delta_cash_amount,
                    }
                )
                # Update amount dict
                if date_trade not in self.amount.keys():
                    self.amount[date_trade] = {}
                self.amount[date_trade].update(
                    {"instrument": self.inst_amount, "cash": self.cash_amount}
                )
                # Update perc dict
                if date_trade not in self.perc.keys():
                    self.perc[date_trade] = {}
                self.perc[date_trade].update(
                    {
                        "instrument": self.inst_amount
                        / (self.inst_amount + self.cash_amount),
                        "cash": self.cash_amount
                        / (self.inst_amount + self.cash_amount),
                    }
                )
                # Update prices dict
                if date_trade not in self.prices.keys():
                    self.prices[date_trade] = {}
                self.prices[date_trade].update(
                    {"instrument": self.last_buy_price, "cash": self.last_trading_price}
                )
                # Update invested capital
                if date_trade not in self.invested_capital.keys():
                    self.invested_capital[date_trade] = {}
                self.invested_capital[date_trade].update({"capital": self.capital})

    def update_accounting_price(self):
        """Update accounting_price dict given prices and amount dict."""
        i = 0
        date_list = list(self.prices.keys())
        for date_trade, value in self.prices.items():
            if i == 0:
                inst_accounting_price = value["instrument"]
                cash_accounting_price = value["cash"]
            else:
                # Set average loading price for instrument
                if self.delta_amount[date_trade]["instrument"] <= 0:
                    inst_accounting_price = self.accounting_price[date_list[i - 1]][
                        "instrument"
                    ]
                else:
                    date_before = date_list[i - 1]
                    amount_before = self.amount[date_before]["instrument"]
                    delta_amount = self.delta_amount[date_trade]["instrument"]
                    price_before = self.prices[date_before]["instrument"]
                    price_buy_now = self.prices[date_trade]["instrument"]
                    inst_accounting_price = (
                        amount_before * price_before + delta_amount * price_buy_now
                    ) / (amount_before + delta_amount)
                # Set average loading price for cash
                if self.delta_amount[date_trade]["cash"] == 0:
                    cash_accounting_price = self.accounting_price[date_list[i - 1]][
                        "cash"
                    ]
                else:
                    date_before = date_list[i - 1]
                    amount_before = self.amount[date_before]["cash"]
                    delta_amount = self.delta_amount[date_trade]["cash"]
                    accounting_price_before = self.accounting_price[date_before]["cash"]
                    price_buy_now = self.prices[date_trade]["cash"]
                    cash_accounting_price = (
                        amount_before * accounting_price_before
                        + delta_amount * price_buy_now
                    ) / (amount_before + delta_amount)

            # Update self.accounting_price dict
            if date_trade not in self.accounting_price.keys():
                self.accounting_price[date_trade] = {}
            self.accounting_price[date_trade].update(
                {"instrument": inst_accounting_price, "cash": cash_accounting_price}
            )
            i += 1

    def update_returns(self, instrument_prices: dict[date, float]):
        """Given average loading price for instrument and cash, and the historical series of instrument as dict
        compute returns and capitalization factor.
        """
        for date_trade, value in self.accounting_price.items():
            inst_accounting_price = value["instrument"]
            list_closing_price = [
                instrument_closing_price
                for instrument_date, instrument_closing_price in instrument_prices.items()
                if instrument_date == date_trade
            ]
            if len(list_closing_price) > 0:
                closing_price = list_closing_price[0]
                instrument_return = closing_price / inst_accounting_price - 1
                if date_trade not in self.returns.keys():
                    self.returns[date_trade] = {}
                self.returns[date_trade].update(
                    {"instrument": instrument_return, "cash": 0}
                )
                if date_trade not in self.capitalization_factor.keys():
                    self.capitalization_factor[date_trade] = {}
                self.capitalization_factor[date_trade].update(
                    {"instrument": 1 + instrument_return, "cash": 0}
                )
                if date_trade not in self.capitalization_factor_strategy.keys():
                    self.capitalization_factor_strategy[date_trade] = {}
                self.capitalization_factor_strategy[date_trade].update(
                    {"instrument": 1 + instrument_return, "cash": 1}
                )

    def update_instrument_cash_value(self):
        """Update self.instrument_cash_value and self.init_ctrv_instrument"""
        for date_trade, value in self.capitalization_factor_strategy.items():
            inst_cap_factor = value["instrument"]
            cash_cap_factor = value["cash"]
            inst_amount = [
                y["instrument"] for x, y in self.amount.items() if x == date_trade
            ][0]
            cash_amount = [
                y["cash"] for x, y in self.amount.items() if x == date_trade
            ][0]
            inst_price = [
                y["instrument"]
                for x, y in self.accounting_price.items()
                if x == date_trade
            ][0]
            cash_price = [
                y["cash"] for x, y in self.accounting_price.items() if x == date_trade
            ][0]
            instrument_value = inst_amount * inst_price * inst_cap_factor
            cash_value = cash_amount * cash_price * cash_cap_factor
            if date_trade not in self.instrument_cash_value.keys():
                self.instrument_cash_value[date_trade] = {}
            self.instrument_cash_value[date_trade].update(
                {"instrument": instrument_value, "cash": cash_value}
            )
            if date_trade not in self.init_ctrv_instrument.keys():
                self.init_ctrv_instrument[date_trade] = {}
            self.init_ctrv_instrument[date_trade].update(
                {"instrument": inst_amount * inst_price}
            )

    def compute_performance(self):
        """Compute instrument performance considering every trade and compute
        strategy performance considering cash in ptf value.
        """
        for date_trade, value in self.instrument_cash_value.items():
            # Update performance instrument
            value_ptf = value["instrument"]
            init_value_ptf = [
                y["instrument"]
                for x, y in self.init_ctrv_instrument.items()
                if x == date_trade
            ][0]
            if date_trade not in self.performance.keys():
                self.performance[date_trade] = {}
            self.performance[date_trade].update(
                {"performance_instrument": value_ptf / init_value_ptf - 1}
            )
            # Update performance strategy
            value_strategy = value["instrument"] + value["cash"]
            init_value_strategy = [
                y["capital"]
                for x, y in self.invested_capital.items()
                if x == date_trade
            ][0]
            self.performance[date_trade].update(
                {"performance_strategy": value_strategy / init_value_strategy - 1}
            )

    def compute_values_and_performances(
        self,
        operation: dict[date, dict[str, int | float | str]],
        instrument_prices: dict[date, float],
    ):
        # Compute operation
        self.insert_operation(operation=operation)
        # Compute amount_position
        self.update_amount_position(instrument_prices)
        # Compute accounting_price
        self.update_accounting_price()
        # Compute returns instrument and cash
        self.update_returns(instrument_prices=instrument_prices)
        # Compute ptf value for instrument
        self.update_instrument_cash_value()
        # Compute ptf performance
        self.compute_performance()
