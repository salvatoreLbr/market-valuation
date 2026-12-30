from datetime import datetime
from enum import Enum

import pandas as pd
import yahooquery as yq

from market_valuation.company import (
    Assets,
    BalanceSheet,
    CashFlow,
    Costs,
    FinancialDataGateway,
    IncomeStatements,
    Info,
    Liabilities,
    Revenues,
)
from market_valuation.info_provider.cache import (
    TTL_FUNDAMENTALS,
    TTL_PRICES,
    ttl_cache,
)


class CurrencyMissing(Exception):
    def __init__(self, messaggio):
        self.messaggio = messaggio


class AssetsVoices(Enum):
    CashAndCashEquivalents = "cash_and_equivalents"
    OtherShortTermInvestments = "other_short_term_investment"
    AccountsReceivable = "accounts_receivable"
    OtherReceivables = "other_receivables"
    TaxesReceivable = "taxes_receivables"
    Inventory = "inventory"
    PrepaidAssets = "prepaid_assets"
    OtherCurrentAssets = "other_current_assets"
    BuildingsAndImprovements = "buildings"
    LandAndImprovements = "land"
    MachineryFurnitureEquipment = "equipment"
    ConstructionInProgress = "construction_in_progress"
    OtherNonCurrentAssets = "other_not_current_assets"
    Goodwill = "goodwill"
    OtherIntangibleAssets = "other_intangible_assets"
    NetPPE = "net_property_plant_equipment"
    RawMaterials = "raw_materials"
    WorkInProcess = "work_in_process"
    FinishedGoods = "finished_goods"
    OtherInventories = "other_inventories"


class LiabilitiesVoices(Enum):
    CommonStock = "common_stock"
    RetainedEarnings = "retained_earnings"
    MinorityInterest = "minority_interest"
    AccountsPayable = "accounts_payable"
    OtherPayable = "other_payable"
    CurrentCapitalLeaseObligation = "current_capital_lease_obligation"
    CurrentProvisions = "short_term_provisions"
    OtherCurrentLiabilities = "other_current_liabilities"
    LongTermDebt = "long_term_debt"
    LongTermCapitalLeaseObligation = "long_term_capital_lease_obligation"
    NonCurrentDeferredTaxesLiabilities = "not_current_deferred_taxes_liabilities"
    OtherNonCurrentLiabilities = "other_not_current_liabilities"
    TradeandOtherPayablesNonCurrent = "trade_other_payables_not_current"
    LongTermProvisions = "long_term_provisions"


class BalanceSheetVoices(Enum):
    WorkingCapital = "working_capital"
    NetTangibleAssets = "net_tangible_assets"
    NetDebt = "net_debt"
    TotalDebt = "total_debt"
    StockholdersEquity = "stockholders_equity"


class IncomeVoices(Enum):
    GrossProfit = "gross_profit"
    InterestIncome = "interest_income"
    OperatingIncome = "operating_income"
    TotalRevenue = "total_revenue"


class CostVoices(Enum):
    Amortization = "amortization"
    CostOfRevenue = "cost_of_revenue"
    DepreciationIncomeStatement = "depreciation"
    InterestExpense = "interest_expense"
    OperatingExpense = "operating_expense"
    TotalExpenses = "total_expense"


class IncomeStatementsVoices(Enum):
    BasicAverageShares = "basic_avg_shares"
    EBIT = "ebit"
    EBITDA = "ebitda"
    NetIncome = "net_income"


class CashFlowVoices(Enum):
    CapitalExpenditure = "capital_expenditure"
    ChangeInInventory = "change_in_inventory"
    ChangeInWorkingCapital = "change_in_working_capital"
    InterestPaidCFO = "interest_paid_cfo"
    InterestReceivedCFO = "interest_received_cfo"
    DeferredTax = "deferred_tax"
    FinancingCashFlow = "financing_cash_flow"
    InvestingCashFlow = "investing_cash_flow"
    OperatingCashFlow = "operating_cash_flow"
    FreeCashFlow = "free_cash_Flow"


class InfoVoices(Enum):
    maxAge = "max_age"
    enterpriseValue = "enterprise_value"
    forwardPE = "forward_pe"
    profitMargins = "profit_margins"
    floatShares = "float_shares"
    sharesOutstanding = "shares_outstanding"
    sharesShort = "shares_short"
    sharesShortPriorMonth = "shares_short_prior_month"
    heldPercentInstitutions = "held_percent_institutions"
    beta = "beta"
    category = "category"
    bookValue = "book_value"
    priceToBook = "price_to_book"
    trailingEps = "trailing_eps"
    forwardEps = "forward_eps"
    enterpriseToRevenue = "enterprise_to_revenue"
    enterpriseToEbitda = "enterprise_to_ebitda"


class SummaryProfileVoices(Enum):
    country = "country"
    industry = "industry"
    sector = "sector"
    fullTimeEmployees = "full_time_employees"


# Funzione di filtro personalizzata per controllare se una chiave è presente nella classe Enum
def filter_func(key: str, class_obj: Enum):
    return key in class_obj.__members__


def create_year_month(df: pd.DataFrame) -> pd.DataFrame:
    df["year"] = df.apply(lambda x: x["asOfDate"].year, axis=1)
    df["month"] = df.apply(lambda x: x["asOfDate"].month, axis=1)
    return df


#: Income statement fields that Yahoo no longer returns for many tickers
# (December 2026): each is filled, where missing, with the first available
# equivalent field. OperatingRevenue is Yahoo's revenue line; D&A from the
# income statement, else the reconciled D&A.
INCOME_STATEMENT_FALLBACK_DICT = {
    "TotalRevenue": ["OperatingRevenue"],
    "DepreciationIncomeStatement": [
        "DepreciationAndAmortizationInIncomeStatement",
        "ReconciledDepreciation",
    ],
}


def fill_fallback_columns(
    df: pd.DataFrame, fallback_dict: dict[str, list[str]]
) -> pd.DataFrame:
    """Fill the missing (absent or NaN) values of each target column with the
    first available source column, in order. The input is not modified."""
    df = df.copy()
    for target, source_list in fallback_dict.items():
        value_series = (
            df[target]
            if target in df.columns
            else pd.Series(float("nan"), index=df.index)
        )
        for source in source_list:
            if source in df.columns:
                value_series = value_series.fillna(df[source])
        if target in df.columns or value_series.notna().any():
            df[target] = value_series
    return df


def create_voices_list(df: pd.DataFrame, obj_enum: Enum) -> list[dict]:
    # Create list of voices
    voices_list: list[dict] = []
    for year in df.year:
        df_filtered = df.loc[df.year == year]
        df_dict = df_filtered.to_dict("list")
        filter_dict = {
            obj_enum[key].value: value[0]
            for key, value in df_dict.items()
            if filter_func(key, obj_enum)
        }
        filter_dict["year"] = year
        filter_dict["month"] = int(df_filtered["month"].values[0])
        voices_list.append(filter_dict)
    return voices_list


def remove_ttm(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.periodType != "TTM"
    return df.loc[idx].reset_index(drop=True)


#: 10-year US Treasury yield (percent)
RISK_FREE_TICKER = "^TNX"


#####################################
#### Cached raw calls to Yahoo ######
#####################################
def _truthy_kwargs(**kwargs) -> dict:
    """Keep only the arguments explicitly set (yahooquery defaults otherwise)."""
    return {key: value for key, value in kwargs.items() if value}


@ttl_cache(TTL_FUNDAMENTALS, cache_if=lambda value: isinstance(value, list))
def _search_quotes(company: str, country: str | None) -> list[dict]:
    return yq.search(query=company, country=country)["quotes"]


@ttl_cache(TTL_FUNDAMENTALS, copy_result=False)
def _ticker_obj(ticker: str) -> yq.Ticker:
    """yahooquery Ticker with session cookies and crumb already initialized."""
    ticker_obj = yq.Ticker(ticker)
    ticker_obj.session.cookies
    ticker_obj.crumb
    return ticker_obj


@ttl_cache(TTL_FUNDAMENTALS, cache_if=lambda value: isinstance(value, pd.DataFrame))
def _fetch_statement(ticker: str, kind: str, **kwargs) -> pd.DataFrame:
    """Raw balance_sheet / cash_flow / income_statement (all currencies)."""
    return getattr(_ticker_obj(ticker), kind)(**kwargs)


@ttl_cache(TTL_PRICES, cache_if=lambda value: isinstance(value, pd.DataFrame))
def _fetch_history(ticker: str, **kwargs) -> pd.DataFrame:
    return _ticker_obj(ticker).history(**kwargs)


def _valid_module(value) -> bool:
    """Cache only non-empty responses whose values are all dicts (errors are str)."""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(item, dict) for item in value.values())
    )


@ttl_cache(TTL_FUNDAMENTALS, cache_if=_valid_module)
def _fetch_module(ticker: str, module: str) -> dict:
    """Raw yahooquery module (e.g. key_stats, summary_profile)."""
    return getattr(_ticker_obj(ticker), module)


class YahooQueryAdapter(FinancialDataGateway):
    def __init__(self) -> None:
        super().__init__()

    def find_ticker(self, company: str, country: str | None = None) -> pd.DataFrame:
        """Find a ticker of a stock, starting from the name.

        Args:
            company (str): name of the stock
            country (Optional[str], optional): Country in which the stock is quoted. Defaults to None.

        Returns:
            pd.DataFrame: _description_
        """
        try:
            quotes_results_list = _search_quotes(company, country)
            quotes_results_df = pd.DataFrame(quotes_results_list)
            fields_df = quotes_results_df.columns
            field_to_drop = []
            for field in [
                "exchange",
                "quoteType",
                "index",
                "score",
                "dispSecIndFlag",
                "isYahooFinance",
            ]:
                if field in fields_df:
                    field_to_drop.append(field)
            quotes_results_df = quotes_results_df.drop(field_to_drop, axis=1)
        except Exception as e:
            print(f"Error in find ticker. Details {e.args[0]}")
            quotes_results_df = pd.DataFrame()
        return quotes_results_df

    def get_ticker(self, ticker: str) -> yq.Ticker:
        return _ticker_obj(ticker)

    def get_risk_free_rate(self) -> float | None:
        """Yield of the 10-year US Treasury (^TNX, quoted in percent).

        Damodaran's equity risk premiums and costs of debt are measured
        against the US T-bond, so this is the consistent risk-free rate.
        """
        history_df = _fetch_history(RISK_FREE_TICKER, period="5d")
        if not isinstance(history_df, pd.DataFrame) or history_df.empty:
            return None
        rate = float(history_df["close"].dropna().iloc[-1]) / 100
        #: Sanity check on the quote scale
        return rate if 0 < rate < 0.2 else None

    def get_balance_sheet(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[BalanceSheet]:
        """Get balance sheet info about a ticker

        Args:
            ticker (str): ticker of stock
            frequency (Optional[str], optional): Display either quarterly or annual data. Could be: 'a' or 'q' Defaults to None.
            trailing (Optional[bool], optional): Include or exclude trailing twelve month (TTM) data. Defaults to None.

        Returns:
            pd.DataFrame: _description_
        """

        kwargs_dict = _truthy_kwargs(frequency=frequency, trailing=trailing)

        statement_df = _fetch_statement(
            ticker, "balance_sheet", **kwargs_dict
        ).reset_index()
        idx_currency_series = statement_df.currencyCode == currency
        if idx_currency_series.sum() == 0:
            raise CurrencyMissing(
                f"Not income_statement available with currency equals to: {currency}"
            )
        else:
            statement_df = statement_df.loc[idx_currency_series].reset_index(drop=True)
        # Remove TTM
        statement_df = remove_ttm(statement_df)
        statement_df = create_year_month(statement_df)

        # List of voices
        assets_values = create_voices_list(statement_df, AssetsVoices)
        liabilities_values = create_voices_list(statement_df, LiabilitiesVoices)
        balance_sheet_values = create_voices_list(statement_df, BalanceSheetVoices)

        # Create list of BalanceSheet class
        years_assets = [
            str(asset["year"]) + "-" + str(asset["month"]) for asset in assets_values
        ]
        years_liabilities = [
            str(liability["year"]) + "-" + str(liability["month"])
            for liability in liabilities_values
        ]
        years_balance_sheet = [
            str(bs["year"]) + "-" + str(bs["month"]) for bs in balance_sheet_values
        ]
        years_months_list = list(
            set(years_assets) & set(years_liabilities) & set(years_balance_sheet)
        )
        balance_sheet_obj_list = []
        for year_month in years_months_list:
            year = int(year_month.split("-")[0])
            month = int(year_month.split("-")[1])
            assets = [
                Assets(**row)
                for row in assets_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            liabilities = [
                Liabilities(**row)
                for row in liabilities_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            balance_sheet_dict = [
                row
                for row in balance_sheet_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            balance_sheet_obj_list.append(
                BalanceSheet(
                    year=year,
                    month=month,
                    assets=assets,
                    liabilities=liabilities,
                    working_capital=balance_sheet_dict.get("working_capital", 0),
                    net_tangible_assets=balance_sheet_dict.get(
                        "net_tangible_assets", 0
                    ),
                    net_debt=balance_sheet_dict.get("net_debt", 0),
                    total_debt=balance_sheet_dict.get("total_debt", 0),
                    stockholders_equity=balance_sheet_dict.get(
                        "stockholders_equity", 0
                    ),
                )
            )

        return balance_sheet_obj_list

    def get_cash_flow(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[CashFlow]:
        """Get cash flow info about a ticker

        Args:
            ticker (str): ticker of stock
            frequency (Optional[str], optional): Display either quarterly or annual data. Could be: 'a' or 'q' Defaults to None.
            trailing (Optional[bool], optional): Include or exclude trailing twelve month (TTM) data. Defaults to None.

        Returns:
            List[CashFlow]: _description_
        """

        kwargs_dict = _truthy_kwargs(frequency=frequency, trailing=trailing)

        statement_df = _fetch_statement(
            ticker, "cash_flow", **kwargs_dict
        ).reset_index()
        idx_currency_series = statement_df.currencyCode == currency
        if idx_currency_series.sum() == 0:
            raise CurrencyMissing(
                f"Not income_statement available with currency equals to: {currency}"
            )
        else:
            statement_df = statement_df.loc[idx_currency_series].reset_index(drop=True)
        # Remove TTM
        statement_df = remove_ttm(statement_df)
        statement_df = create_year_month(statement_df)

        # List of voices
        cash_flow_values = create_voices_list(statement_df, CashFlowVoices)
        # Create list of IncomeStatement class
        years_cash_flow = [
            str(cf["year"]) + "-" + str(cf["month"]) for cf in cash_flow_values
        ]
        cash_flow_obj_list = []
        for year_month in years_cash_flow:
            year = int(year_month.split("-")[0])
            month = int(year_month.split("-")[1])
            income_stmt = [
                (
                    row["capital_expenditure"]
                    if "capital_expenditure" in row.keys()
                    else 0,
                    row["change_in_inventory"]
                    if "change_in_inventory" in row.keys()
                    else 0,
                    row["change_in_working_capital"]
                    if "change_in_working_capital" in row.keys()
                    else 0,
                    row["interest_paid_cfo"]
                    if "interest_paid_cfo" in row.keys()
                    else 0,
                    row["interest_received_cfo"]
                    if "interest_received_cfo" in row.keys()
                    else 0,
                    row["deferred_tax"] if "deferred_tax" in row.keys() else 0,
                    row["financing_cash_flow"]
                    if "financing_cash_flow" in row.keys()
                    else 0,
                    row["investing_cash_flow"]
                    if "investing_cash_flow" in row.keys()
                    else 0,
                    row["operating_cash_flow"]
                    if "operating_cash_flow" in row.keys()
                    else 0,
                    row["free_cash_Flow"] if "free_cash_Flow" in row.keys() else 0,
                )
                for row in cash_flow_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            cash_flow_obj_list.append(
                CashFlow(
                    year=year,
                    month=month,
                    capital_expenditure=income_stmt[0],
                    change_in_inventory=income_stmt[1],
                    change_in_working_capital=income_stmt[2],
                    interest_paid_cfo=income_stmt[3],
                    interest_received_cfo=income_stmt[4],
                    deferred_tax=income_stmt[5],
                    financing_cash_flow=income_stmt[6],
                    investing_cash_flow=income_stmt[7],
                    operating_cash_flow=income_stmt[8],
                    free_cash_Flow=income_stmt[9],
                )
            )

        return cash_flow_obj_list

    def get_historical_prices(
        self,
        ticker: str,
        period: str | None = "max",
        interval: str | None = "1d",
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        adj_timezone: bool | None = None,
        adj_ohlc: bool | None = None,
    ) -> pd.DataFrame:
        """Get historical prices infos about a ticker.

        Args:
            ticker (str): ticker of stock
            period (Optional[str]): Length of time. Could be: ['1d', '5d', '7d', '60d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max']
            interval (Optional[str]): Time between data points. Could be: ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo']
            start (Optional[Union[str, datetime]]): Specific starting date to pull data from. If a string is passed, use the format YYYY-MM-DD
            end (Optional[Union[str, datetime]]): Specific ending date. If a string is passed, use the format YYYY-MM-DD
            adj_timezone (Optional[bool]): Adjust datetime to the specific symbol's timezone
            adj_ohlc (Optional[bool]): Calculates an adjusted open, high, low and close prices according to split and dividend information

        Returns:
            pd.DataFrame: _description_
        """
        kwargs_dict = _truthy_kwargs(
            period=period,
            interval=interval,
            start=start,
            end=end,
            adj_timezone=adj_timezone,
            adj_ohlc=adj_ohlc,
        )
        #: For italian stocks set start date equals to 2002-01-01 (when change currency to EUR)
        if "period" not in kwargs_dict.keys() and "start" not in kwargs_dict.keys():
            if ".MI" in ticker:
                kwargs_dict["start"] = "2002-01-01"
            else:
                kwargs_dict["start"] = "1984-01-01"
        history_df = _fetch_history(ticker, **kwargs_dict).reset_index()
        #: Cast date field as date if it is datetime
        history_df.date = history_df.date.apply(
            lambda x: x.date() if isinstance(x, datetime) else x
        )
        return history_df

    def get_income_statement(
        self,
        ticker: str,
        frequency: str | None = None,
        trailing: bool | None = None,
        currency: str | None = "EUR",
    ) -> list[IncomeStatements]:
        """Get income statement info about a ticker

        Args:
            ticker (str): ticker of stock
            frequency (Optional[str], optional): Display either quarterly or annual data. Could be: 'a' or 'q' Defaults to None.
            trailing (Optional[bool], optional): Include or exclude trailing twelve month (TTM) data. Defaults to None.

        Returns:
            List[IncomeStatements]: _description_
        """

        kwargs_dict = _truthy_kwargs(frequency=frequency, trailing=trailing)

        statement_df = _fetch_statement(
            ticker, "income_statement", **kwargs_dict
        ).reset_index()
        idx_currency_series = statement_df.currencyCode == currency
        if idx_currency_series.sum() == 0:
            raise CurrencyMissing(
                f"Not income_statement available with currency equals to: {currency}"
            )
        else:
            statement_df = statement_df.loc[idx_currency_series].reset_index(drop=True)
        # Remove TTM
        statement_df = remove_ttm(statement_df)
        statement_df = create_year_month(statement_df)
        statement_df = fill_fallback_columns(
            statement_df, INCOME_STATEMENT_FALLBACK_DICT
        )

        # List of voices
        costs_values = create_voices_list(statement_df, CostVoices)
        income_values = create_voices_list(statement_df, IncomeVoices)
        income_stmt_values = create_voices_list(statement_df, IncomeStatementsVoices)

        # Create list of IncomeStatement class
        years_costs = [
            str(cost["year"]) + "-" + str(cost["month"]) for cost in costs_values
        ]
        years_income = [
            str(income["year"]) + "-" + str(income["month"]) for income in income_values
        ]
        years_income_stmt = [
            str(stms["year"]) + "-" + str(stms["month"]) for stms in income_stmt_values
        ]
        years_months_list = list(
            set(years_costs) & set(years_income) & set(years_income_stmt)
        )
        income_stmt_obj_list = []
        for year_month in years_months_list:
            year = int(year_month.split("-")[0])
            month = int(year_month.split("-")[1])
            costs = [
                Costs(**row)
                for row in costs_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            income = [
                Revenues(**row)
                for row in income_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            income_stmt = [
                (
                    row["basic_avg_shares"] if "basic_avg_shares" in row.keys() else 0,
                    row["ebit"] if "ebit" in row.keys() else 0,
                    row["ebitda"] if "ebitda" in row.keys() else 0,
                    row["net_income"] if "net_income" in row.keys() else 0,
                )
                for row in income_stmt_values
                if (row["year"] == year) & (row["month"] == month)
            ][0]
            income_stmt_obj_list.append(
                IncomeStatements(
                    year=year,
                    month=month,
                    basic_avg_shares=income_stmt[0],
                    costs=costs,
                    ebit=income_stmt[1],
                    ebitda=income_stmt[2],
                    net_income=income_stmt[3],
                    revenues=income,
                )
            )
        return income_stmt_obj_list

    def get_info(
        self,
        ticker: str,
    ) -> Info:
        """Get info about a ticker

        Args:
            ticker (str): ticker of stock

        Returns:
            List[IncomeStatements]: _description_
        """
        module_dict = _fetch_module(ticker, "key_stats")
        key_stats_dict = module_dict[ticker]
        keys_to_get = [key for key in InfoVoices.__members__]
        keys_to_get.append("52WeekChange")
        filter_dict = {
            key: value for key, value in key_stats_dict.items() if key in keys_to_get
        }
        values_to_get = [value.value for value in InfoVoices.__members__.values()]
        dict_conversion = dict(zip(keys_to_get, values_to_get))
        if "52WeekChange" in filter_dict:
            filter_dict["yearly_change"] = filter_dict.pop("52WeekChange")
        else:
            filter_dict["yearly_change"] = 0
        for key, item in dict_conversion.items():
            if key in filter_dict:
                if filter_dict[key] != {}:
                    filter_dict[item] = filter_dict.pop(key)
                else:
                    filter_dict.pop(key)
        info_obj = Info(**filter_dict)

        return info_obj

    def get_summary_profile(
        self,
        ticker: str,
    ) -> dict:
        """Get summary profile info about a ticker

        Args:
            ticker (str): ticker of stock

        Returns:
            List[IncomeStatements]: _description_
        """
        module_dict = _fetch_module(ticker, "summary_profile")
        profile_dict = module_dict[ticker]
        keys_to_get = [key for key in SummaryProfileVoices.__members__]
        filter_dict = {
            key: value for key, value in profile_dict.items() if key in keys_to_get
        }

        return filter_dict
