"""Instrument module for portfolio management.

This module provides the Instrument class, which tracks and computes
portfolio operations, positions, accounting prices, returns, and
performance metrics for a single financial instrument.
"""

from datetime import date, timedelta


class InsufficientFundsError(Exception):
    """Raised when a sell operation exceeds the available instrument quantity."""


class InvalidOperationError(Exception):
    """Raised when an operation type is not recognized."""


class InsufficientCapitalError(Exception):
    """Raised when a buy operation cannot be fully covered by available cash."""


class Instrument:
    """Represents a financial instrument in a portfolio.

    Tracks operations (buy/sell), positions, accounting prices, returns,
    and performance metrics over time.

    Attributes:
        id: Unique identifier for the instrument.
        ticker: Trading symbol of the instrument.
        name: Full name of the instrument.
        operation: Dictionary of operations indexed by date.
        delta_amount: Daily changes in instrument and cash amounts.
        amount: Cumulative instrument and cash amounts per day.
        percentage: Portfolio allocation percentages per day.
        prices: Buy/sell prices for instrument and cash per day.
        accounting_price: Average cost basis per day.
        invested_capital: Total capital invested per day.
        returns: Periodic returns per day.
        capitalization_factor: Cumulative return factors per day.
        capitalization_factor_strategy: Strategy return factors per day.
        instrument_cash_value: Instrument and cash market values per day.
        initial_instrument_value: Initial counter-value of instruments per day.
        performance: Performance metrics per day.
    """

    def __init__(self, id: int, ticker: str, name: str) -> None:
        self.id = id
        self.ticker = ticker
        self.name = name

        # State dictionaries indexed by date
        self.operation: dict[date, dict[str, int | float | str]] = {}
        self.delta_amount: dict[date, dict[str, float]] = {}
        self.amount: dict[date, dict[str, float]] = {}
        self.percentage: dict[date, dict[str, float]] = {}
        self.prices: dict[date, dict[str, float]] = {}
        self.accounting_price: dict[date, dict[str, float]] = {}
        self.invested_capital: dict[date, dict[str, float]] = {}
        self.returns: dict[date, dict[str, float]] = {}
        self.capitalization_factor: dict[date, dict[str, float]] = {}
        self.capitalization_factor_strategy: dict[date, dict[str, float]] = {}
        self.instrument_cash_value: dict[date, dict[str, float]] = {}
        self.initial_instrument_value: dict[date, dict[str, float]] = {}
        self.performance: dict[date, dict[str, float]] = {}

        # Running balances
        self.inst_amount: float = 0
        self.cash_amount: float = 0
        self.capital: float = 0
        self.last_buy_price: float = 0
        self.last_trading_price: float = 0

    def insert_operation(
        self, operation: dict[date, dict[str, int | float | str]]
    ) -> None:
        """Insert operations into the internal state.

        Args:
            operation: Dictionary mapping dates to operation details.
                Each operation must contain 'amount', 'price', and 'buy_sell' keys.

        Raises:
            InvalidOperationError: If the operation type is not 'buy' or 'sell'.
        """
        for key, value in operation.items():
            buy_sell = value["buy_sell"]

            if buy_sell == "buy":
                amount_b_s = value["amount"]
            elif buy_sell == "sell":
                amount_b_s = -value["amount"]
            else:
                raise InvalidOperationError(
                    f"Invalid operation type '{buy_sell}' on {key}. "
                    "Expected 'buy' or 'sell'."
                )

            self.operation.setdefault(key, {})
            self.operation[key].update(
                {
                    "amount": value["amount"],
                    "price": value["price"],
                    "buy_sell": buy_sell,
                    "amount_b_s": amount_b_s,
                }
            )

    def create_calendar_event(self, instrument_prices: dict[date, float]) -> list:
        """Create a calendar of trading days from the price series.

        Args:
            instrument_prices: Dictionary mapping dates to closing prices.

        Returns:
            A list of dates spanning from the first to the last price date,
            including all calendar days in between.
        """
        event_dates = list(instrument_prices.keys())
        if not event_dates:
            return []

        min_date = min(event_dates)
        max_date = max(event_dates)
        delta_days = (max_date - min_date).days

        return [min_date + timedelta(days=x) for x in range(delta_days + 1)]

    def _handle_buy_operation(self, trade_date: date) -> tuple:
        """Process a buy operation and return delta amounts.

        Args:
            trade_date: The date of the buy operation.

        Returns:
            A tuple of (delta_inst_amount, delta_cash_amount).

        Raises:
            InsufficientCapitalError: If cash is insufficient and not zero-initial.
        """
        op = self.operation[trade_date]
        self.last_buy_price = op["price"]
        self.last_trading_price = op["price"]

        amount = op["amount"]
        price = op["price"]

        if self.cash_amount == 0:
            # Initial capital injection
            self.capital += amount * price
            delta_cash_amount = 0.0
        elif self.cash_amount - amount < 0:
            # Partial buy: use all available cash, increase capital for the rest
            shortfall = amount - self.cash_amount
            self.capital += shortfall * price
            delta_cash_amount = -self.cash_amount
        else:
            # Full buy covered by cash
            delta_cash_amount = -amount

        delta_inst_amount = amount
        return delta_inst_amount, delta_cash_amount

    def _handle_sell_operation(self, trade_date: date) -> tuple:
        """Process a sell operation and return delta amounts.

        Args:
            trade_date: The date of the sell operation.

        Returns:
            A tuple of (delta_inst_amount, delta_cash_amount).

        Raises:
            InsufficientFundsError: If selling more instruments than owned.
        """
        op = self.operation[trade_date]
        self.last_trading_price = op["price"]

        if op["amount"] > self.inst_amount:
            raise InsufficientFundsError(
                f"Cannot sell {op['amount']} units on {trade_date}. "
                f"Only {self.inst_amount} units are available."
            )

        delta_inst_amount = -op["amount"]
        delta_cash_amount = -delta_inst_amount
        return delta_inst_amount, delta_cash_amount

    def update_amount_position(self, instrument_prices: dict[date, float]) -> None:
        """Update portfolio positions based on operations.

        Computes and stores delta amounts, cumulative amounts, percentages,
        prices, and invested capital for each trading day.

        Args:
            instrument_prices: Dictionary mapping dates to closing prices.
        """
        calendar_event = self.create_calendar_event(instrument_prices)

        for trade_date in calendar_event:
            if trade_date in self.operation:
                op = self.operation[trade_date]

                if op["buy_sell"] == "buy":
                    delta_inst_amount, delta_cash_amount = self._handle_buy_operation(
                        trade_date
                    )
                elif op["buy_sell"] == "sell":
                    delta_inst_amount, delta_cash_amount = self._handle_sell_operation(
                        trade_date
                    )
                else:
                    raise InvalidOperationError(
                        f"Invalid operation '{op['buy_sell']}' on {trade_date}."
                    )
            else:
                delta_inst_amount = 0.0
                delta_cash_amount = 0.0

            self.inst_amount += delta_inst_amount
            self.cash_amount += delta_cash_amount

            # Update delta amounts
            self.delta_amount.setdefault(trade_date, {})
            self.delta_amount[trade_date].update(
                {
                    "instrument": delta_inst_amount,
                    "cash": delta_cash_amount,
                }
            )

            # Update cumulative amounts
            self.amount.setdefault(trade_date, {})
            self.amount[trade_date].update(
                {"instrument": self.inst_amount, "cash": self.cash_amount}
            )

            # Update portfolio allocation percentages
            total = self.inst_amount + self.cash_amount
            self.percentage.setdefault(trade_date, {})
            if total != 0:
                self.percentage[trade_date].update(
                    {
                        "instrument": self.inst_amount / total,
                        "cash": self.cash_amount / total,
                    }
                )
            else:
                self.percentage[trade_date].update(
                    {
                        "instrument": 0.0,
                        "cash": 0.0,
                    }
                )

            # Update prices
            self.prices.setdefault(trade_date, {})
            self.prices[trade_date].update(
                {"instrument": self.last_buy_price, "cash": self.last_trading_price}
            )

            # Update invested capital
            self.invested_capital.setdefault(trade_date, {})
            self.invested_capital[trade_date].update({"capital": self.capital})

    def update_accounting_price(self) -> None:
        """Compute the weighted average accounting price for each trading day.

        For instruments, the average cost basis is updated only on buy operations.
        For cash, the average is updated whenever cash flows occur.
        """
        date_list = list(self.prices.keys())

        for i, trade_date in enumerate(date_list):
            if i == 0:
                # First day: accounting price equals the transaction price
                inst_accounting_price = self.prices[trade_date]["instrument"]
                cash_accounting_price = self.prices[trade_date]["cash"]
            else:
                prev_date = date_list[i - 1]

                # Instrument average cost basis
                if self.delta_amount[trade_date]["instrument"] <= 0:
                    # No buy: carry forward previous accounting price
                    inst_accounting_price = self.accounting_price[prev_date][
                        "instrument"
                    ]
                else:
                    # Weighted average on new buy
                    prev_amount = self.amount[prev_date]["instrument"]
                    delta_amount = self.delta_amount[trade_date]["instrument"]
                    prev_price = self.prices[prev_date]["instrument"]
                    current_price = self.prices[trade_date]["instrument"]

                    inst_accounting_price = (
                        prev_amount * prev_price + delta_amount * current_price
                    ) / (prev_amount + delta_amount)

                # Cash average cost basis
                if self.delta_amount[trade_date]["cash"] == 0:
                    cash_accounting_price = self.accounting_price[prev_date]["cash"]
                else:
                    prev_amount = self.amount[prev_date]["cash"]
                    delta_amount = self.delta_amount[trade_date]["cash"]
                    prev_accounting_price = self.accounting_price[prev_date]["cash"]
                    current_price = self.prices[trade_date]["cash"]

                    cash_accounting_price = (
                        prev_amount * prev_accounting_price
                        + delta_amount * current_price
                    ) / (prev_amount + delta_amount)

            self.accounting_price.setdefault(trade_date, {})
            self.accounting_price[trade_date].update(
                {"instrument": inst_accounting_price, "cash": cash_accounting_price}
            )

    def update_returns(self, instrument_prices: dict[date, float]) -> None:
        """Compute periodic returns and capitalization factors.

        Returns are calculated as the ratio between the closing price and
        the accounting price. Cash returns are assumed to be zero.

        Args:
            instrument_prices: Dictionary mapping dates to closing prices.
        """
        for trade_date in self.accounting_price:
            if trade_date not in instrument_prices:
                continue

            closing_price = instrument_prices[trade_date]
            inst_accounting_price = self.accounting_price[trade_date]["instrument"]

            if inst_accounting_price == 0:
                continue

            instrument_return = closing_price / inst_accounting_price - 1

            self.returns.setdefault(trade_date, {})
            self.returns[trade_date].update(
                {"instrument": instrument_return, "cash": 0}
            )

            self.capitalization_factor.setdefault(trade_date, {})
            self.capitalization_factor[trade_date].update(
                {"instrument": 1 + instrument_return, "cash": 0}
            )

            self.capitalization_factor_strategy.setdefault(trade_date, {})
            self.capitalization_factor_strategy[trade_date].update(
                {"instrument": 1 + instrument_return, "cash": 1}
            )

    def update_instrument_cash_value(self) -> None:
        """Compute the market value of instruments and cash for each trading day.

        Uses capitalization factors to adjust the accounting values to market values.
        """
        for trade_date in self.capitalization_factor_strategy:
            cap_factor = self.capitalization_factor_strategy[trade_date]
            inst_cap_factor = cap_factor["instrument"]
            cash_cap_factor = cap_factor["cash"]

            inst_amount = self.amount[trade_date]["instrument"]
            cash_amount = self.amount[trade_date]["cash"]
            inst_price = self.accounting_price[trade_date]["instrument"]
            cash_price = self.accounting_price[trade_date]["cash"]

            instrument_value = inst_amount * inst_price * inst_cap_factor
            cash_value = cash_amount * cash_price * cash_cap_factor

            self.instrument_cash_value.setdefault(trade_date, {})
            self.instrument_cash_value[trade_date].update(
                {"instrument": instrument_value, "cash": cash_value}
            )

            self.initial_instrument_value.setdefault(trade_date, {})
            self.initial_instrument_value[trade_date].update(
                {"instrument": inst_amount * inst_price}
            )

    def compute_performance(self) -> None:
        """Compute performance metrics for the instrument and the overall strategy.

        Instrument performance is calculated relative to the initial counter-value.
        Strategy performance includes both instrument and cash values.
        """
        for trade_date in self.instrument_cash_value:
            values = self.instrument_cash_value[trade_date]
            init_values = self.initial_instrument_value[trade_date]
            capital = self.invested_capital[trade_date]["capital"]

            value_instrument = values["instrument"]
            init_value_instrument = init_values["instrument"]
            value_strategy = values["instrument"] + values["cash"]

            self.performance.setdefault(trade_date, {})

            # Instrument performance
            if init_value_instrument != 0:
                perf_instrument = value_instrument / init_value_instrument - 1
            else:
                perf_instrument = 0.0

            # Strategy performance
            if capital != 0:
                perf_strategy = value_strategy / capital - 1
            else:
                perf_strategy = 0.0

            self.performance[trade_date].update(
                {
                    "performance_instrument": perf_instrument,
                    "performance_strategy": perf_strategy,
                }
            )

    def compute_values_and_performances(
        self,
        operation: dict[date, dict[str, int | float | str]],
        instrument_prices: dict[date, float],
    ) -> None:
        """Execute the full computation pipeline for portfolio analysis.

        This method orchestrates all computation steps in the correct order:
        1. Insert operations
        2. Update position amounts
        3. Compute accounting prices
        4. Calculate returns
        5. Compute market values
        6. Calculate performance metrics

        Args:
            operation: Dictionary mapping dates to operation details.
            instrument_prices: Dictionary mapping dates to closing prices.
        """
        self.insert_operation(operation)
        self.update_amount_position(instrument_prices)
        self.update_accounting_price()
        self.update_returns(instrument_prices)
        self.update_instrument_cash_value()
        self.compute_performance()
