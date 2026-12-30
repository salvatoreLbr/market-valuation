from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np
import pandas as pd


class Assets:
    def __init__(
        self,
        cash_and_equivalents: float | None = 0,
        other_short_term_investment: float | None = 0,
        accounts_receivable: float | None = 0,
        other_receivables: float | None = 0,
        taxes_receivables: float | None = 0,
        inventory: float | None = 0,
        prepaid_assets: float | None = 0,
        other_current_assets: float | None = 0,
        buildings: float | None = 0,
        land: float | None = 0,
        equipment: float | None = 0,
        construction_in_progress: float | None = 0,
        other_not_current_assets: float | None = 0,
        goodwill: float | None = 0,
        other_intangible_assets: float | None = 0,
        net_property_plant_equipment: float | None = 0,
        raw_materials: float | None = 0,
        work_in_process: float | None = 0,
        finished_goods: float | None = 0,
        other_inventories: float | None = 0,
        year: int | None = None,
        month: int | None = None,
    ) -> None:
        self.cash_and_equivalents = (
            0 if np.isnan(cash_and_equivalents) else cash_and_equivalents / 1e6
        )
        self.other_short_term_investment = (
            0
            if np.isnan(other_short_term_investment)
            else other_short_term_investment / 1e6
        )
        self.accounts_receivable = (
            0 if np.isnan(accounts_receivable) else accounts_receivable / 1e6
        )
        self.other_receivables = (
            0 if np.isnan(other_receivables) else other_receivables / 1e6
        )
        self.taxes_receivables = (
            0 if np.isnan(taxes_receivables) else taxes_receivables / 1e6
        )
        self.inventory = 0 if np.isnan(inventory) else inventory / 1e6
        self.prepaid_assets = 0 if np.isnan(prepaid_assets) else prepaid_assets / 1e6
        self.other_current_assets = (
            0 if np.isnan(other_current_assets) else other_current_assets / 1e6
        )
        self.buildings = 0 if np.isnan(buildings) else buildings / 1e6
        self.land = 0 if np.isnan(land) else land / 1e6
        self.equipment = 0 if np.isnan(equipment) else equipment / 1e6
        self.construction_in_progress = (
            0 if np.isnan(construction_in_progress) else construction_in_progress / 1e6
        )
        self.other_not_current_assets = (
            0 if np.isnan(other_not_current_assets) else other_not_current_assets / 1e6
        )
        self.goodwill = 0 if np.isnan(goodwill) else goodwill / 1e6
        self.other_intangible_assets = (
            0 if np.isnan(other_intangible_assets) else other_intangible_assets / 1e6
        )
        self.net_property_plant_equipment = (
            0
            if np.isnan(net_property_plant_equipment)
            else net_property_plant_equipment / 1e6
        )
        self.raw_materials = 0 if np.isnan(raw_materials) else raw_materials / 1e6
        self.work_in_process = 0 if np.isnan(work_in_process) else work_in_process / 1e6
        self.finished_goods = 0 if np.isnan(finished_goods) else finished_goods / 1e6
        self.other_inventories = (
            0 if np.isnan(other_inventories) else other_inventories / 1e6
        )
        self.year = year
        self.month = month

    def get_current_assets(self) -> float:
        return (
            self.cash_and_equivalents
            + self.other_short_term_investment
            + self.accounts_receivable
            + self.other_receivables
            + self.taxes_receivables
            + self.inventory
            + self.prepaid_assets
            + self.other_current_assets
        )

    def get_operating_current_assets(self) -> float:
        """Current assets net of cash and short-term investments (operating NWC)."""
        return (
            self.get_current_assets()
            - self.cash_and_equivalents
            - self.other_short_term_investment
        )

    def get_cash_and_investments(self) -> float:
        return self.cash_and_equivalents + self.other_short_term_investment

    def get_long_term_assets(self) -> float:
        return (
            self.buildings
            + self.land
            + self.equipment
            + self.construction_in_progress
            + self.other_not_current_assets
            + self.goodwill
            + self.net_property_plant_equipment
        )

    def get_inventories(self) -> float:
        return (
            self.raw_materials
            + self.work_in_process
            + self.finished_goods
            + self.other_inventories
        )

    def get_intangible_assets(self) -> float:
        return self.goodwill + self.other_intangible_assets

    def get_tangible_assets(self) -> float:
        return (
            self.buildings
            + self.equipment
            + self.construction_in_progress
            + self.net_property_plant_equipment
            + self.raw_materials
            + self.finished_goods
            + self.other_inventories
        )


class Liabilities:
    def __init__(
        self,
        common_stock: float | None = 0,
        retained_earnings: float | None = 0,
        minority_interest: float | None = 0,
        accounts_payable: float | None = 0,
        other_payable: float | None = 0,
        current_capital_lease_obligation: float | None = 0,
        short_term_provisions: float | None = 0,
        other_current_liabilities: float | None = 0,
        long_term_debt: float | None = 0,
        long_term_capital_lease_obligation: float | None = 0,
        not_current_deferred_taxes_liabilities: float | None = 0,
        other_not_current_liabilities: float | None = 0,
        trade_other_payables_not_current: float | None = 0,
        long_term_provisions: float | None = 0,
        year: int | None = None,
        month: int | None = None,
    ) -> None:
        self.common_stock = 0 if np.isnan(common_stock) else common_stock / 1e6
        self.retained_earnings = (
            0 if np.isnan(retained_earnings) else retained_earnings / 1e6
        )
        self.minority_interest = (
            0 if np.isnan(minority_interest) else minority_interest / 1e6
        )
        self.accounts_payable = (
            0 if np.isnan(accounts_payable) else accounts_payable / 1e6
        )
        self.other_payable = 0 if np.isnan(other_payable) else other_payable / 1e6
        self.current_capital_lease_obligation = (
            0
            if np.isnan(current_capital_lease_obligation)
            else current_capital_lease_obligation / 1e6
        )
        self.short_term_provisions = (
            0 if np.isnan(short_term_provisions) else short_term_provisions / 1e6
        )
        self.other_current_liabilities = (
            0
            if np.isnan(other_current_liabilities)
            else other_current_liabilities / 1e6
        )
        self.long_term_debt = 0 if np.isnan(long_term_debt) else long_term_debt / 1e6
        self.long_term_capital_lease_obligation = (
            0
            if np.isnan(long_term_capital_lease_obligation)
            else long_term_capital_lease_obligation / 1e6
        )
        self.not_current_deferred_taxes_liabilities = (
            0
            if np.isnan(not_current_deferred_taxes_liabilities)
            else not_current_deferred_taxes_liabilities / 1e6
        )
        self.other_not_current_liabilities = (
            0
            if np.isnan(other_not_current_liabilities)
            else other_not_current_liabilities / 1e6
        )
        self.trade_other_payables_not_current = (
            0
            if np.isnan(trade_other_payables_not_current)
            else trade_other_payables_not_current / 1e6
        )
        self.long_term_provisions = (
            0 if np.isnan(long_term_provisions) else long_term_provisions / 1e6
        )
        self.year = year
        self.month = month

    def get_current_liabilities(self):
        return (
            self.accounts_payable
            + self.other_payable
            + self.current_capital_lease_obligation
            + self.short_term_provisions
            + self.other_current_liabilities
        )

    def get_operating_current_liabilities(self):
        """Non-financial current liabilities (leases are financial debt)."""
        return (
            self.accounts_payable
            + self.other_payable
            + self.short_term_provisions
            + self.other_current_liabilities
        )

    def get_long_term_debt(self):
        return (
            self.long_term_debt
            + self.long_term_capital_lease_obligation
            + self.not_current_deferred_taxes_liabilities
            + self.other_not_current_liabilities
            + self.trade_other_payables_not_current
            + self.long_term_provisions
        )

    def get_equity(self):
        return self.common_stock + self.retained_earnings + self.minority_interest


class BalanceSheet:
    def __init__(
        self,
        year: int,
        month: int,
        assets: Assets,
        liabilities: Liabilities,
        working_capital: float
        | None = 0,  # capitale circolante netto = attivo corrente - passivo corrente
        net_tangible_assets: float | None = 0,  # attività materiali - passività totali
        net_debt: float | None = 0,
        total_debt: float | None = 0,
        stockholders_equity: float | None = 0,
    ) -> None:
        self.year = year
        self.month = month
        self.assets = assets
        self.liabilities = liabilities
        self.working_capital = 0 if np.isnan(working_capital) else working_capital / 1e6
        self.net_tangible_assets = (
            0 if np.isnan(net_tangible_assets) else net_tangible_assets / 1e6
        )
        self.net_debt = 0 if np.isnan(net_debt) else net_debt / 1e6
        #: Financial debt (short + long term borrowings and leases)
        self.total_debt = 0 if np.isnan(total_debt) else total_debt / 1e6
        self.stockholders_equity = (
            0 if np.isnan(stockholders_equity) else stockholders_equity / 1e6
        )

    def get_book_equity(self) -> float:
        """Total stockholders' equity (fallback: sum of the equity items)."""
        if self.stockholders_equity != 0:
            return self.stockholders_equity
        return self.liabilities.get_equity()

    def get_net_debt(self) -> float:
        """Financial debt minus cash and short-term investments."""
        return self.total_debt - self.assets.get_cash_and_investments()

    def compute_working_capital(self) -> float:
        return (
            self.assets.get_current_assets()
            - self.liabilities.get_current_liabilities()
        )

    def compute_net_receivables(self) -> float:
        return self.assets.accounts_receivable - self.liabilities.accounts_payable


class Revenues:
    def __init__(
        self,
        gross_profit: float | None = 0,
        interest_income: float | None = 0,
        operating_income: float | None = 0,
        total_revenue: float | None = 0,
        year: int | None = None,
        month: int | None = None,
    ) -> None:
        self.gross_profit = 0 if np.isnan(gross_profit) else gross_profit / 1e6
        self.interest_income = 0 if np.isnan(interest_income) else interest_income / 1e6
        self.operating_income = (
            0 if np.isnan(operating_income) else operating_income / 1e6
        )
        self.total_revenue = 0 if np.isnan(total_revenue) else total_revenue / 1e6
        self.year = year
        self.month = month


class Costs:
    def __init__(
        self,
        amortization: float | None = 0,
        cost_of_revenue: float | None = 0,
        depreciation: float | None = 0,
        interest_expense: float | None = 0,
        operating_expense: float | None = 0,
        total_expense: float | None = 0,
        year: int | None = None,
        month: int | None = None,
    ) -> None:
        self.amortization = 0 if np.isnan(amortization) else amortization / 1e6
        self.cost_of_revenue = 0 if np.isnan(cost_of_revenue) else cost_of_revenue / 1e6
        self.depreciation = 0 if np.isnan(depreciation) else depreciation / 1e6
        self.interest_expense = (
            0 if np.isnan(interest_expense) else interest_expense / 1e6
        )
        self.operating_expense = (
            0 if np.isnan(operating_expense) else operating_expense / 1e6
        )
        self.total_expense = total_expense
        self.year = year
        self.month = month

    @property
    def total_expense(self):
        return self._total_expense

    @total_expense.setter
    def total_expense(self, total_expense):
        if (np.isnan(total_expense)) | (total_expense == 0):
            #: Yahoo TotalExpenses = cost of revenue + operating expense
            # (interest is a financing cost, excluded from EBIT)
            self._total_expense = self.cost_of_revenue + self.operating_expense
        else:
            self._total_expense = total_expense / 1e6


class IncomeStatements:
    def __init__(
        self,
        year: int,
        month: int,
        costs: Costs,
        revenues: Revenues,
        basic_avg_shares: float | None = 0,
        ebit: float | None = 0,
        ebitda: float | None = 0,
        net_income: float | None = 0,
    ) -> None:
        self.year = year
        self.month = month
        self.basic_avg_shares = (
            0 if np.isnan(basic_avg_shares) else basic_avg_shares / 1e6
        )
        self.costs = costs
        self.ebit = 0 if np.isnan(ebit) else ebit / 1e6
        self.ebitda = 0 if np.isnan(ebitda) else ebitda / 1e6
        self.net_income = 0 if np.isnan(net_income) else net_income / 1e6
        self.revenues = revenues


class CashFlow:
    def __init__(
        self,
        capital_expenditure: float | None = 0,
        change_in_inventory: float | None = 0,
        change_in_working_capital: float | None = 0,
        interest_paid_cfo: float | None = 0,
        interest_received_cfo: float | None = 0,
        deferred_tax: float | None = 0,
        financing_cash_flow: float | None = 0,
        investing_cash_flow: float | None = 0,
        operating_cash_flow: float | None = 0,
        free_cash_Flow: float | None = 0,
        year: int | None = None,
        month: int | None = None,
    ) -> None:
        self.capital_expenditure = (
            0 if np.isnan(capital_expenditure) else capital_expenditure / 1e6
        )
        self.change_in_inventory = (
            0 if np.isnan(change_in_inventory) else change_in_inventory / 1e6
        )
        self.change_in_working_capital = (
            0
            if np.isnan(change_in_working_capital)
            else change_in_working_capital / 1e6
        )
        self.interest_paid_cfo = (
            0 if np.isnan(interest_paid_cfo) else interest_paid_cfo / 1e6
        )
        self.interest_received_cfo = (
            0 if np.isnan(interest_received_cfo) else interest_received_cfo / 1e6
        )
        self.deferred_tax = 0 if np.isnan(deferred_tax) else deferred_tax / 1e6
        self.financing_cash_flow = (
            0 if np.isnan(financing_cash_flow) else financing_cash_flow / 1e6
        )
        self.investing_cash_flow = (
            0 if np.isnan(investing_cash_flow) else investing_cash_flow / 1e6
        )
        self.operating_cash_flow = (
            0 if np.isnan(operating_cash_flow) else operating_cash_flow / 1e6
        )
        self.free_cash_Flow = 0 if np.isnan(free_cash_Flow) else free_cash_Flow / 1e6
        self.year = year
        self.month = month


class Info:
    def __init__(
        self,
        max_age: int | None = 0,
        enterprise_value: float | None = 0,
        forward_pe: float | None = 0,
        profit_margins: float | None = 0,
        float_shares: float | None = 0,
        shares_outstanding: float | None = 0,
        shares_short: float | None = 0,
        shares_short_prior_month: float | None = 0,
        held_percent_institutions: float | None = 0,
        beta: float | None = 1,
        category: float | None = None,
        book_value: float | None = 0,
        price_to_book: float | None = 0,
        trailing_eps: float | None = 0,
        forward_eps: float | None = 0,
        enterprise_to_revenue: float | None = 0,
        enterprise_to_ebitda: float | None = 0,
        yearly_change: float | None = 0,
    ):
        self.max_age = max_age
        self.enterprise_value = (
            0 if np.isnan(enterprise_value) else enterprise_value / 1e6
        )
        self.forward_pe = forward_pe
        self.profit_margins = profit_margins
        self.float_shares = 0 if np.isnan(float_shares) else float_shares / 1e6
        self.shares_outstanding = (
            0 if np.isnan(shares_outstanding) else shares_outstanding / 1e6
        )
        self.shares_short = 0 if np.isnan(shares_short) else shares_short / 1e6
        self.shares_short_prior_month = (
            0 if np.isnan(shares_short_prior_month) else shares_short_prior_month / 1e6
        )
        self.held_percent_institutions = held_percent_institutions
        self.beta = 1 if np.isnan(beta) else beta
        self.category = category
        self.book_value = 0 if np.isnan(book_value) else book_value / 1e6
        self.price_to_book = price_to_book
        self.trailing_eps = trailing_eps
        self.forward_eps = forward_eps
        self.enterprise_to_revenue = enterprise_to_revenue
        self.enterprise_to_ebitda = enterprise_to_ebitda
        self.yearly_change = yearly_change


class SummaryProfile:
    def __init__(
        self,
        country: str,
        industry: str,
        sector: str,
        full_time_employees: str,
    ) -> None:
        self.country = country
        self.industry = industry
        self.sector = sector
        self.full_time_employees = full_time_employees


class FinancialDataGateway(ABC):
    @abstractmethod
    def get_risk_free_rate(self) -> float | None:
        """Annual risk-free rate as a fraction (None if not available)."""
        ...

    @abstractmethod
    def find_ticker(self, company: str, country: str | None = None) -> pd.DataFrame: ...

    @abstractmethod
    def get_info(
        self,
        ticker: str,
    ) -> Info: ...

    @abstractmethod
    def get_summary_profile(
        self,
        ticker: str,
    ) -> dict: ...

    @abstractmethod
    def get_balance_sheet(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[BalanceSheet]: ...

    @abstractmethod
    def get_income_statement(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[IncomeStatements]: ...

    @abstractmethod
    def get_historical_prices(
        self,
        ticker: str,
        period: str | None = None,
        interval: str | None = None,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        adj_timezone: bool | None = None,
        adj_ohlc: bool | None = None,
    ) -> pd.DataFrame: ...

    @abstractmethod
    def get_cash_flow(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[CashFlow]: ...


class Company:
    def __init__(
        self,
        gateway: FinancialDataGateway,
        name: str | None = None,
        country: str | None = None,
        ticker: str | None = None,
        balance_sheet: list[BalanceSheet] | None = None,
        cash_flow: list[CashFlow] | None = None,
        income_statement: list[IncomeStatements] | None = None,
        info: Info | None = None,
        summary_profile: SummaryProfile | None = None,
        partita_iva: str | None = None,
    ) -> None:
        self._gateway = gateway
        self.ticker = ticker
        self.balance_sheet = balance_sheet
        self.cash_flow = cash_flow
        self.country = country
        self.income_statement = income_statement
        self.name = name
        self.info = info
        self.summary_profile = summary_profile
        self.partita_iva = partita_iva

    def find_ticker(self, company: str, country: str | None = None) -> pd.DataFrame:
        return self._gateway.find_ticker(company, country)

    def get_info(self, ticker: str | None = None) -> Info:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        try:
            info = self._gateway.get_info(ticker)
        except Exception as e:
            print(
                f"Company's infos not got by Financial Data Provider. Error detail: {e.args[0]}"
            )
            info = Info()
        return info

    def get_summary_profile(self, ticker: str | None = None) -> dict:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        try:
            summary_profile = self._gateway.get_summary_profile(ticker)
        except Exception as e:
            print(
                f"Summary profile not got by Financial Data Provider. Error detail: {e.args[0]}"
            )
            summary_profile = {}
        return summary_profile

    def get_historical_prices(
        self,
        ticker: str | None = None,
        period: str | None = "max",
        interval: str | None = "1d",
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        adj_timezone: bool | None = None,
        adj_ohlc: bool | None = None,
    ) -> pd.DataFrame:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        return self._gateway.get_historical_prices(
            ticker,
            period,
            interval,
            start,
            end,
            adj_timezone,
            adj_ohlc,
        )

    def get_balance_sheet(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[BalanceSheet]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        return self._gateway.get_balance_sheet(ticker, frequency, trailing, currency)

    def get_income_statement(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[IncomeStatements]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        return self._gateway.get_income_statement(ticker, frequency, trailing, currency)

    def get_cash_flow(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[CashFlow]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        return self._gateway.get_cash_flow(ticker, frequency, trailing, currency)

    def get_net_receivables(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        net_receivables_list = [
            (bs.year, bs.compute_net_receivables()) for bs in balance_sheet_list
        ]
        return sorted(net_receivables_list, key=lambda x: x[0])

    def get_inventories(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        inventories_list = [
            (bs.year, bs.assets.get_inventories()) for bs in balance_sheet_list
        ]
        return sorted(inventories_list, key=lambda x: x[0])

    def get_current_assets(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        current_assets_list = [
            (bs.year, bs.assets.get_current_assets()) for bs in balance_sheet_list
        ]
        return sorted(current_assets_list, key=lambda x: x[0])

    def get_current_liabilities(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        current_liabilities_list = [
            (bs.year, bs.liabilities.get_current_liabilities())
            for bs in balance_sheet_list
        ]
        return sorted(current_liabilities_list, key=lambda x: x[0])

    def get_total_debt(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        total_debt_list = [
            (
                bs.year,
                bs.liabilities.get_current_liabilities()
                + bs.liabilities.get_long_term_debt(),
            )
            for bs in balance_sheet_list
        ]
        return sorted(total_debt_list, key=lambda x: x[0])

    def get_total_equity(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        total_equity_list = [
            (bs.year, bs.liabilities.get_equity()) for bs in balance_sheet_list
        ]
        return sorted(total_equity_list, key=lambda x: x[0])

    def _balance_sheet_items(
        self,
        extractor,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        """(year, extractor(balance_sheet)) sorted by year."""
        ticker = ticker or self.ticker
        if ticker is None:
            raise Exception("!!! ticker and self.ticker not defined !!!")
        balance_sheet_list = self.get_balance_sheet(
            ticker, frequency, trailing, currency
        )
        item_list = [(bs.year, extractor(bs)) for bs in balance_sheet_list]
        return sorted(item_list, key=lambda x: x[0])

    def get_operating_current_assets(self, **kwargs) -> list[tuple[int, float]]:
        """Current assets excluding cash and short-term investments."""
        return self._balance_sheet_items(
            lambda bs: bs.assets.get_operating_current_assets(), **kwargs
        )

    def get_operating_current_liabilities(self, **kwargs) -> list[tuple[int, float]]:
        """Current liabilities excluding financial ones (lease obligations)."""
        return self._balance_sheet_items(
            lambda bs: bs.liabilities.get_operating_current_liabilities(), **kwargs
        )

    def get_financial_debt(self, **kwargs) -> list[tuple[int, float]]:
        """Interest-bearing debt (Yahoo TotalDebt, leases included)."""
        return self._balance_sheet_items(lambda bs: bs.total_debt, **kwargs)

    def get_net_debt(self, **kwargs) -> list[tuple[int, float]]:
        """Financial debt minus cash and short-term investments."""
        return self._balance_sheet_items(lambda bs: bs.get_net_debt(), **kwargs)

    def get_book_equity(self, **kwargs) -> list[tuple[int, float]]:
        """Total stockholders' equity."""
        return self._balance_sheet_items(lambda bs: bs.get_book_equity(), **kwargs)

    def get_risk_free_rate(self) -> float | None:
        try:
            return self._gateway.get_risk_free_rate()
        except Exception as e:
            print(f"Risk-free rate not available. Details: {e}")
            return None

    def get_revenues(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        income_statement_list = self.get_income_statement(
            ticker, frequency, trailing, currency
        )
        revenues_list = [
            (income_stmt.revenues.year, income_stmt.revenues.total_revenue)
            for income_stmt in income_statement_list
        ]
        return sorted(revenues_list, key=lambda x: x[0])

    def get_costs(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        income_statement_list = self.get_income_statement(
            ticker, frequency, trailing, currency
        )
        costs_list = [
            (income_stmt.costs.year, income_stmt.costs.total_expense)
            for income_stmt in income_statement_list
        ]
        return sorted(costs_list, key=lambda x: x[0])

    def get_depreciation(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        income_statement_list = self.get_income_statement(
            ticker, frequency, trailing, currency
        )
        depreciation_list = [
            (income_stmt.costs.year, income_stmt.costs.depreciation)
            for income_stmt in income_statement_list
        ]
        return sorted(depreciation_list, key=lambda x: x[0])

    def get_capex(
        self,
        ticker: str | None = None,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[tuple[int, float]]:
        if not ticker:
            if self.ticker is not None:
                ticker = self.ticker
            else:
                raise Exception("!!! ticker and self.ticker not defined !!!")
        cash_flow_list = self.get_cash_flow(ticker, frequency, trailing, currency)
        capex_list = [
            (cash_flow.year, -cash_flow.capital_expenditure)
            for cash_flow in cash_flow_list
        ]
        return sorted(capex_list, key=lambda x: x[0])
