from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
from scipy.stats import norm
from thefuzz import fuzz

from market_valuation.company import Company
from market_valuation.instrument import Frequency
from market_valuation.progress import ProgressCallback, progress_updater
from market_valuation.single_name.backtest_engine import (
    TRADING_DAYS_PER_YEAR,
    TRANSACTION_COST_RATE,
    buy_hold_return,
    expanding_zscore,
    grid_threshold_backtest,
    mfi,
    period_returns,
    rsi,
    simulate_trades,
    strategy_return,
)

#: Fallback for the 10-year US Treasury yield when it can't be downloaded
DEFAULT_RISK_FREE_RATE = 0.04


class FundamentalAnalysis:
    """Inputs and building blocks of the DCF (FCFF discounted at the WACC).

    Monetary amounts are in millions of ``currency`` (as the balance sheet
    objects); ratios and rates are fractions.
    """

    def __init__(
        self,
        erp_crp_tx_df: pd.DataFrame,
        debt_cost_df: pd.DataFrame,
        company: Company,
        currency: str | None = "EUR",
    ):
        self.currency = currency
        self.erp_crp_tx_df = erp_crp_tx_df
        self.debt_cost_df = debt_cost_df
        self.company = company
        summary_profile_dict = self.company.get_summary_profile()
        self.country = summary_profile_dict.get("country", "")
        self.industry_type = summary_profile_dict.get("industry", "")
        #: Capital structure (latest balance sheet)
        self.financial_debt = self.company.get_financial_debt(currency=currency)[-1][1]
        self.net_debt = self.company.get_net_debt(currency=currency)[-1][1]
        self.book_equity = self.company.get_book_equity(currency=currency)[-1][1]
        #: Historical series [(year, value)] sorted by year
        self.revenues_list = self.company.get_revenues(currency=currency)
        self.costs_list = self.company.get_costs(currency=currency)
        self.depreciation_list = self.company.get_depreciation(currency=currency)
        self.capex_list = self.company.get_capex(currency=currency)
        #: Operating working capital: current assets net of cash and
        # short-term investments, and non-financial current liabilities
        self.attivo_a_breve = self.company.get_operating_current_assets(
            currency=currency
        )
        self.passivo_a_breve = self.company.get_operating_current_liabilities(
            currency=currency
        )
        #: Filled by compute_wacc (kept for transparency)
        self.risk_free_rate: float | None = None
        self.cost_of_equity: float | None = None
        self.cost_of_debt: float | None = None

    def _country_row(self, column: str) -> float:
        idx_country_series = self.erp_crp_tx_df.Country == self.country
        if idx_country_series.sum() > 0:
            return float(self.erp_crp_tx_df.loc[idx_country_series, column].values[0])
        return float(self.erp_crp_tx_df[column].mean())

    def get_tax_rate(self) -> float:
        """Marginal corporate tax rate of the country (average if unknown)."""
        return self._country_row("Corporate Tax Rate")

    def compute_cost_of_equity(self, risk_free_rate: float) -> float:
        """CAPM: re = rf + beta * ERP_country.

        Damodaran's country "Equity Risk Premium" already includes the
        country risk premium (mature market ERP + CRP), so CRP is not
        added again.
        """
        beta = self.company.get_info().beta
        return risk_free_rate + beta * self._country_row("Equity Risk Premium")

    def compute_cost_of_debt(self) -> float:
        """Pre-tax cost of debt of the industry (fuzzy match on its name)."""
        industry_name_list = self.debt_cost_df["Industry Name"].tolist()
        target_name = self.industry_type if self.industry_type else "Total Market"
        best_match = max(
            industry_name_list, key=lambda name: fuzz.ratio(target_name, name)
        )
        return float(
            self.debt_cost_df.loc[
                self.debt_cost_df["Industry Name"] == best_match, "Cost of Debt"
            ].values[0]
        )

    def compute_wacc(
        self,
        tax_rate: float | None = None,
        market_equity: float | None = None,
        risk_free_rate: float | None = None,
    ) -> float:
        """WACC = re * E/(D+E) + rd * (1 - t) * D/(D+E).

        - E: market value of equity (market capitalization) when given,
          book equity otherwise; D: financial debt.
        - rf: 10-year US Treasury yield (consistent with Damodaran's ERP and
          cost of debt), ``DEFAULT_RISK_FREE_RATE`` if not available.
        """
        if tax_rate is None:
            tax_rate = self.get_tax_rate()
        if risk_free_rate is None:
            risk_free_rate = self.company.get_risk_free_rate()
        if risk_free_rate is None:
            risk_free_rate = DEFAULT_RISK_FREE_RATE
        self.risk_free_rate = risk_free_rate
        self.cost_of_equity = self.compute_cost_of_equity(risk_free_rate)
        self.cost_of_debt = self.compute_cost_of_debt()

        equity_value = (
            market_equity
            if market_equity is not None and market_equity > 0
            else self.book_equity
        )
        debt_value = max(self.financial_debt, 0.0)
        if equity_value + debt_value <= 0:
            return self.cost_of_equity
        equity_weight = equity_value / (equity_value + debt_value)
        debt_weight = debt_value / (equity_value + debt_value)
        return (
            self.cost_of_equity * equity_weight
            + self.cost_of_debt * (1 - tax_rate) * debt_weight
        )

    @staticmethod
    def _mean_ratio(numerator_list: list, denominator_list: list) -> float:
        """Mean of numerator/denominator over the years present in both series.

        Years with a zero or missing value in either series, or a
        non-positive denominator (revenues, costs), are skipped; 0 when no
        year is usable.
        """
        denominator_dict = dict(denominator_list)
        ratio_list = [
            value / denominator_dict[year]
            for year, value in numerator_list
            if year in denominator_dict
            and value != 0
            and denominator_dict[year] > 0
            and np.isfinite(value)
            and np.isfinite(denominator_dict[year])
        ]
        return float(np.mean(ratio_list)) if ratio_list else 0.0

    @staticmethod
    def _latest_value(item_list: list) -> float:
        """Latest non-zero finite value of a [(year, value)] series, else 0."""
        value_list = [v for _, v in item_list if v != 0 and np.isfinite(v)]
        return value_list[-1] if value_list else 0.0

    @classmethod
    def _latest_nwc(cls, assets_list: list, liabilities_list: list) -> float:
        """Operating NWC of the latest year with both sides available.

        Falls back to the latest value of each side when no year has both.
        """
        liabilities_dict = {
            year: value
            for year, value in liabilities_list
            if value != 0 and np.isfinite(value)
        }
        common_year_list = [
            year
            for year, value in assets_list
            if year in liabilities_dict and value != 0 and np.isfinite(value)
        ]
        if common_year_list:
            year = max(common_year_list)
            return dict(assets_list)[year] - liabilities_dict[year]
        return cls._latest_value(assets_list) - cls._latest_value(liabilities_list)

    def get_simulation_element(self) -> tuple[dict, dict]:
        """Ratios driving the DCF, each averaged over the same years."""
        #: Latest valid (positive) revenue: a zero, missing or negative last
        # year would collapse or flip the sign of the simulated paths
        revenue_t = self._latest_value(
            [rev for rev in self.revenues_list if rev[1] > 0]
        )
        costs_ratio = self._mean_ratio(self.costs_list, self.revenues_list)
        #: Latest available depreciation (the series is sorted by year)
        depreciation = self._latest_value(self.depreciation_list)
        #: Capex / revenues (capex is a positive outflow)
        capex_ratio = self._mean_ratio(self.capex_list, self.revenues_list)
        #: Operating working capital ratios
        credit_ratio = self._mean_ratio(self.attivo_a_breve, self.revenues_list)
        payables_ratio = self._mean_ratio(self.passivo_a_breve, self.costs_list)
        ccn_t = self._latest_nwc(self.attivo_a_breve, self.passivo_a_breve)

        simulation_element_dict = {
            "revenue_t": revenue_t,
            "costs_ratio": costs_ratio,
            "capex_ratio": capex_ratio,
            "credit_ratio": credit_ratio,
            "payables_ratio": payables_ratio,
            "ccn_t": ccn_t,
            "depreciation": depreciation,
        }

        balance_info_ev_dict = {
            "depreciation_list": self.depreciation_list,
            "attivo_a_breve": self.attivo_a_breve,
            "passivo_a_breve": self.passivo_a_breve,
        }

        return simulation_element_dict, balance_info_ev_dict

    @staticmethod
    def compute_cashflow(
        revenues_path: np.ndarray,
        simulation_element: dict,
        tax_rate: float,
        wacc: float,
    ) -> tuple[np.ndarray, float | np.ndarray, list]:
        """Free cash flow to the firm and terminal value for revenue paths.

        ``revenues_path`` is one path (1-D) or many paths (2-D, one per row).
        Costs are Yahoo's total expenses, which already include D&A:
        - EBIT = revenues - costs; EBITDA = EBIT + D&A
        - NOPAT = EBIT - max(EBIT, 0) * t
        - FCFF = NOPAT + D&A - capex - ΔNWC
        - net investment = capex - D&A + ΔNWC
        - ROC_incr = ΔNOPAT_n / net investment_{n-1}; plowback b = net
          investment_n / NOPAT_n; g = b * ROC_incr (reported for information)
        - terminal value at year n, assuming that after the horizon new
          investments earn their cost of capital (RONIC = WACC):
          TV = NOPAT_{n+1} / WACC, with NOPAT_{n+1} ≈ NOPAT_n.

        Returns (FCFF, TV, detail list). The detail list (one dict per year)
        is filled only for a single path.
        """
        revenues_array = np.asarray(revenues_path, dtype=float)
        is_single_path = revenues_array.ndim == 1
        revenues_array = np.atleast_2d(revenues_array)
        if revenues_array.shape[1] < 3:
            raise Exception("!!! revenues_path has to have at least 3 elements")
        if wacc <= 0:
            raise ValueError(f"WACC must be positive, got {wacc}")

        depreciation = simulation_element["depreciation"]
        cost_array = revenues_array * simulation_element["costs_ratio"]
        ebit_array = revenues_array - cost_array
        ebitda_array = ebit_array + depreciation
        taxes_array = np.clip(ebit_array, 0, None) * tax_rate
        nopat_array = ebit_array - taxes_array
        #: Operating net working capital and its change
        nwc_array = (
            simulation_element["credit_ratio"] * revenues_array
            - simulation_element["payables_ratio"] * cost_array
        )
        nwc_prev_array = np.concatenate(
            (
                np.full((nwc_array.shape[0], 1), simulation_element["ccn_t"]),
                nwc_array[:, :-1],
            ),
            axis=1,
        )
        delta_nwc_array = nwc_array - nwc_prev_array
        capex_array = revenues_array * simulation_element["capex_ratio"]
        fcff_array = nopat_array + depreciation - capex_array - delta_nwc_array

        net_investment_array = capex_array - depreciation + delta_nwc_array
        with np.errstate(divide="ignore", invalid="ignore"):
            roc_incr_array = (nopat_array[:, -1] - nopat_array[:, -2]) / (
                net_investment_array[:, -2]
            )
            plowback_array = net_investment_array[:, -1] / nopat_array[:, -1]
        growth_array = plowback_array * roc_incr_array
        terminal_value_array = nopat_array[:, -1] / wacc

        cashflow_detail_list = []
        if is_single_path:
            for i in range(revenues_array.shape[1]):
                cashflow_detail_list.append(
                    {
                        "revenues": revenues_array[0, i],
                        "costs": cost_array[0, i],
                        "ebitda": ebitda_array[0, i],
                        "ebit": ebit_array[0, i],
                        "capex": capex_array[0, i],
                        "deltaCcn": delta_nwc_array[0, i],
                        "taxRate": tax_rate,
                        "fcf": fcff_array[0, i],
                        "rocIncr": roc_incr_array[0],
                        "plowbackRatio": plowback_array[0],
                        "growthRate": growth_array[0],
                    }
                )
            return fcff_array[0], float(terminal_value_array[0]), cashflow_detail_list
        return fcff_array, terminal_value_array, cashflow_detail_list


def compute_ev(
    simulation_element: dict,
    tax_rate: float,
    wacc: float,
    revenues: np.ndarray,
) -> tuple[float | np.ndarray, list]:
    """Enterprise value = sum_t FCFF_t / (1+WACC)^t + TV / (1+WACC)^n.

    ``revenues`` is one path (returns a float) or a 2-D array of paths
    (returns one EV per path).
    """
    fcff_array, terminal_value, cashflow_detail_list = (
        FundamentalAnalysis.compute_cashflow(
            revenues, simulation_element, tax_rate, wacc
        )
    )
    n_years = np.shape(fcff_array)[-1]
    discount_array = (1 + wacc) ** -np.arange(1, n_years + 1)
    ev = fcff_array @ discount_array + terminal_value * discount_array[-1]
    if np.ndim(ev) == 0:
        ev = float(ev)
    return ev, cashflow_detail_list


def _as_date(value) -> date:
    """Normalize datetime / Timestamp / datetime64 values to ``datetime.date``."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    if isinstance(value, datetime):
        return value.date()
    return value


def frequency_window(frequency: Frequency) -> int:
    """Number of trading sessions in one period of ``frequency``."""
    return max(1, int(round(TRADING_DAYS_PER_YEAR / frequency.value)))


@dataclass(frozen=True)
class ReturnStats:
    """Mean and volatility of the returns over ``window`` sessions, and the
    90% interval [5th, 95th percentile] under a normal distribution."""

    window: int
    mean: float
    std: float
    lower_90: float
    upper_90: float


@dataclass(frozen=True)
class ReturnsDistribution:
    daily: ReturnStats
    weekly: ReturnStats
    monthly: ReturnStats

    @property
    def annual_volatility(self) -> float:
        """Monthly volatility scaled to one year (sqrt of 12 months)."""
        return self.monthly.std * np.sqrt(Frequency.MENSILE.value)


def _return_stats(close_array: np.ndarray, window: int) -> ReturnStats:
    returns_array = period_returns(close_array, window)
    returns_array = returns_array[np.isfinite(returns_array)]
    mean = float(np.mean(returns_array)) if len(returns_array) else np.nan
    std = float(np.std(returns_array, ddof=1)) if len(returns_array) > 1 else np.nan
    return ReturnStats(
        window=window,
        mean=mean,
        std=std,
        lower_90=float(norm.ppf(0.05, loc=mean, scale=std)),
        upper_90=float(norm.ppf(0.95, loc=mean, scale=std)),
    )


def returns_distribution(close_series: pd.Series) -> ReturnsDistribution:
    """Daily, weekly (5 sessions) and monthly (21 sessions) returns
    ``C_t / C_{t-w} - 1`` and their normal approximation."""
    close_array = close_series.to_numpy(float)
    return ReturnsDistribution(
        daily=_return_stats(close_array, frequency_window(Frequency.GIORNALIERA)),
        weekly=_return_stats(close_array, frequency_window(Frequency.SETTIMANALE)),
        monthly=_return_stats(close_array, frequency_window(Frequency.MENSILE)),
    )


class TechnicalAnalysis:
    def __init__(self, price: pd.DataFrame):
        self.price = price

    def get_returns_df(self, frequency: Frequency) -> pd.DataFrame:
        """Returns over one ``frequency`` period: close_t / close_{t-w} - 1."""
        window = frequency_window(frequency)
        if self.price.shape[0] <= window * 2:
            raise Exception("price dataframe too short")
        price_df = self.price.loc[:, ["symbol", "date", "high", "low", "close"]].copy()
        price_df["return"] = period_returns(price_df.close.to_numpy(float), window)
        return price_df.dropna()

    def _indicator(self, column_list: list[str], func, name: str) -> pd.DataFrame:
        """Apply ``func`` to the rows where ``column_list`` are available and
        return a one-column DataFrame aligned to ``self.price.index``
        (NaN dropped)."""
        valid_array = self.price[column_list].notna().all(axis=1).to_numpy()
        value_array = np.full(valid_array.shape, np.nan)
        input_array_list = [
            self.price.loc[valid_array, column].to_numpy(float)
            for column in column_list
        ]
        value_array[valid_array] = func(*input_array_list)
        return pd.DataFrame({name: value_array}, index=self.price.index).dropna()

    def compute_rsi(self, days: int, method: str = "wilder") -> pd.DataFrame:
        """RSI on close-to-close changes (see ``backtest_engine.rsi``)."""
        return self._indicator(
            ["close"],
            lambda close_array: rsi(close_array, days, method=method),
            "RSI",
        )

    def compute_mfi(self, days: int) -> pd.DataFrame:
        """Money Flow Index (see ``backtest_engine.mfi``)."""
        return self._indicator(
            ["high", "low", "close", "volume"],
            lambda high_array, low_array, close_array, volume_array: mfi(
                high_array, low_array, close_array, volume_array, days
            ),
            "MFI",
        )


def compute_entry_exit_level_rsi_mfi(df: pd.DataFrame, col: str):
    #: Hypothesis: buy at high and sell at low a day after signal
    df["buy"] = -1 * (df.loc[:, col].shift(1) < df.loc[:, "buy_level"])
    df["sell"] = 1 * (df.loc[:, col].shift(1) > df.loc[:, "sell_level"])
    df["buy&sell"] = df.buy * df.high + df.sell * df.low
    #: Buy and sell signals on the same day (buy_level > sell_level): no operation
    df.loc[(df.buy != 0) & (df.sell != 0), "buy&sell"] = 0

    return df


def compute_entry_exit_level_ret(
    df: pd.DataFrame, col_buy: str, col_sell: str
) -> pd.DataFrame:
    """Entry/exit levels for the returns-distribution strategy.

    If buy and sell signals happen on the same day no operation is done.
    """
    df["buy"] = -1 * (df.loc[:, col_buy].shift(1) < df.loc[:, "buy_level"])
    df["sell"] = 1 * (df.loc[:, col_sell].shift(1) > df.loc[:, "sell_level"])
    df["buy&sell"] = df.buy * df.high + df.sell * df.low
    df.loc[(df.buy != 0) & (df.sell != 0), "buy&sell"] = 0

    return df


def _trade_list(
    entry_array: np.ndarray,
    exit_array: np.ndarray,
    date_array: np.ndarray,
    high_array: np.ndarray,
    low_array: np.ndarray,
) -> list[tuple[date, str, float]]:
    """Chronological list of (date, "buy"/"sell", price) operations."""
    trade_tuple_list = [(int(i), "buy", float(high_array[i])) for i in entry_array]
    trade_tuple_list += [(int(i), "sell", float(low_array[i])) for i in exit_array]
    trade_tuple_list.sort(key=lambda trade_tuple: trade_tuple[0])
    return [
        (date_array[i], operation, price) for i, operation, price in trade_tuple_list
    ]


class PLStrategy:
    """Profit & loss of a long-only strategy described by the columns
    ``buy`` (-1), ``sell`` (1), ``buy&sell`` (<0 buy, >0 sell, 0 nothing),
    ``high``, ``low`` and ``date``. Returns are net of ``cost_rate``, the
    prices of the trades are the market ones."""

    def __init__(
        self,
        df: pd.DataFrame,
        mark_to_market: bool = True,
        cost_rate: float = TRANSACTION_COST_RATE,
    ):
        self.pl_strategy_df = df
        self.cost_rate = cost_rate
        self.mark_to_market = mark_to_market

    def compute_pl(self) -> tuple[float, float, list[tuple[date, str, float]]]:
        strategy_df = self.pl_strategy_df
        if strategy_df.empty:
            return np.nan, 0.0, []
        buy_flag_array = (strategy_df.buy == -1).to_numpy()
        sell_flag_array = (strategy_df.sell == 1).to_numpy()
        #: A day flagged both buy and sell does nothing
        flagged_array = buy_flag_array ^ sell_flag_array
        buy_sell_array = strategy_df["buy&sell"].to_numpy(float)
        high_array = strategy_df.high.to_numpy(float)
        low_array = strategy_df.low.to_numpy(float)
        entry_array, exit_array = simulate_trades(
            flagged_array & (buy_sell_array < 0), flagged_array & (buy_sell_array > 0)
        )
        ret_buy_hold = buy_hold_return(high_array, low_array, self.cost_rate)
        ret_strategy, _ = strategy_return(
            entry_array,
            exit_array,
            high_array,
            low_array,
            self.mark_to_market,
            self.cost_rate,
        )
        trade_list = _trade_list(
            entry_array,
            exit_array,
            strategy_df["date"].tolist(),
            high_array,
            low_array,
        )
        return ret_buy_hold, ret_strategy, trade_list


RSI_MFI_BUY_LEVEL_MAX = 47
RSI_MFI_SELL_LEVEL_MAX = 82
RSI_MFI_LEVEL_STEP = 2


def compute_rsi_mfi(
    indicator: str,
    min_buy_level: int,
    min_sell_level: int,
    prices: pd.DataFrame,
    days: int,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> pd.DataFrame:
    """Backtest every (buy_level, sell_level) pair for one indicator window."""
    if indicator == "rsi":
        indicator_results_df = TechnicalAnalysis(prices).compute_rsi(days)
    elif indicator == "mfi":
        indicator_results_df = TechnicalAnalysis(prices).compute_mfi(days)
    else:
        raise Exception(f"{indicator} indicator not valid indicator value!")
    col = indicator_results_df.columns[0]
    joined_df = prices.join(indicator_results_df).dropna().reset_index(drop=True)

    buy_level_array = np.arange(
        min_buy_level, RSI_MFI_BUY_LEVEL_MAX, RSI_MFI_LEVEL_STEP
    )
    sell_level_array = np.arange(
        min_sell_level, RSI_MFI_SELL_LEVEL_MAX, RSI_MFI_LEVEL_STEP
    )
    if joined_df.empty:
        return pd.DataFrame(
            columns=[
                "days",
                "buy_sell_levels",
                "buy_level",
                "sell_level",
                "ret_strategy",
            ]
        )
    grid_array = grid_threshold_backtest(
        joined_df[col].to_numpy(float),
        joined_df.high.to_numpy(float),
        joined_df.low.to_numpy(float),
        buy_level_array,
        sell_level_array,
        cost_rate=cost_rate,
    )
    buy_grid_array, sell_grid_array = np.meshgrid(
        buy_level_array, sell_level_array, indexing="ij"
    )
    return pd.DataFrame(
        {
            "days": days,
            "buy_sell_levels": [
                int(f"{buy_level}{sell_level}")
                for buy_level, sell_level in zip(
                    buy_grid_array.ravel(), sell_grid_array.ravel(), strict=True
                )
            ],
            "buy_level": buy_grid_array.ravel(),
            "sell_level": sell_grid_array.ravel(),
            "ret_strategy": grid_array.ravel(),
        }
    )


def parallel_computing_rsi_mfi(
    indicator: str,
    min_buy_level: int,
    min_sell_level: int,
    prices: pd.DataFrame,
    days_list: list[int],
    progress_callback: ProgressCallback | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> pd.DataFrame:
    """Grid search over indicator windows and levels.

    The kernels are vectorized, so a process pool is not needed.
    """
    update = progress_updater(len(days_list), progress_callback)
    result_df_list = []
    for days in days_list:
        result_df_list.append(
            compute_rsi_mfi(
                indicator, min_buy_level, min_sell_level, prices, days, cost_rate
            )
        )
        update()
    return pd.concat(result_df_list, axis=0, ignore_index=True)


#####################################
#### Returns distribution strategy ##
#####################################
RET_RESULT_COLUMN_LIST = [
    "frequency_buy",
    "buy_level",
    "frequency_sell",
    "sell_level",
    "ret_strategy",
    "n_trades",
    "last_trade_date",
    "last_trade_type",
    "last_trade_price",
    "ret_buy_hold",
]


class RetDistributionBacktest:
    """Strategy on the distribution of period returns.

    For each frequency the z-score of the period return against the
    distribution of the past returns is computed once:
    z_t = (r_t - mean(r_<t)) / std(r_<t), r_t = C_t / C_{t-w} - 1.
    Buy on day t if z^buy_{t-1} < buy_level, sell if z^sell_{t-1} > sell_level.
    """

    MIN_ROWS = 10

    def __init__(
        self, prices_df: pd.DataFrame, cost_rate: float = TRANSACTION_COST_RATE
    ):
        self.cost_rate = cost_rate
        base_df = prices_df.loc[:, ["symbol", "date", "high", "low", "close"]]
        base_df = base_df.dropna(subset=["high", "low", "close"]).reset_index(drop=True)
        self.prices_df = base_df
        self.high_array = base_df.high.to_numpy(float)
        self.low_array = base_df.low.to_numpy(float)
        self.date_array = np.array(
            [_as_date(value) for value in base_df.date], dtype=object
        )
        self._zscore_dict: dict[Frequency, np.ndarray] = {}
        self._start_dict: dict[Frequency, int] = {}
        self._signal_dict: dict[tuple[str, float, Frequency], np.ndarray] = {}

    def zscore(self, frequency: Frequency) -> np.ndarray:
        if frequency not in self._zscore_dict:
            window = frequency_window(frequency)
            if self.prices_df.shape[0] <= window * 2:
                raise Exception("price dataframe too short")
            return_array = period_returns(self.prices_df.close.to_numpy(float), window)
            zscore_array = expanding_zscore(return_array)
            valid_index_array = np.flatnonzero(~np.isnan(zscore_array))
            if valid_index_array.size <= self.MIN_ROWS:
                raise Exception("Prices history not enough long")
            self._zscore_dict[frequency] = zscore_array
            self._start_dict[frequency] = int(valid_index_array[0])
        return self._zscore_dict[frequency]

    def _signal(self, side: str, level: float, frequency: Frequency) -> np.ndarray:
        """Signal for day t computed on z_{t-1} (full length, bool)."""
        key_tuple = (side, float(level), frequency)
        if key_tuple not in self._signal_dict:
            zscore_array = self.zscore(frequency)
            signal_array = np.zeros(zscore_array.shape, dtype=bool)
            with np.errstate(invalid="ignore"):
                if side == "buy":
                    signal_array[1:] = zscore_array[:-1] < level
                else:
                    signal_array[1:] = zscore_array[:-1] > level
            self._signal_dict[key_tuple] = signal_array
        return self._signal_dict[key_tuple]

    def run(
        self,
        buy_level: float,
        freq_buy: Frequency,
        sell_level: float,
        freq_sell: Frequency,
        start_date: date | None = None,
    ) -> dict:
        """Backtest one parameter set; returns raw results (indices are global).

        With ``start_date`` the strategy starts flat on that date (out of
        sample): the earlier prices only feed the z-scores.
        """
        self.zscore(freq_buy)
        self.zscore(freq_sell)
        start = max(self._start_dict[freq_buy], self._start_dict[freq_sell])
        # First row of the common sample has no previous signal
        offset = start + 1
        if start_date is not None:
            first_row = int(np.searchsorted(self.date_array, _as_date(start_date)))
            offset = max(offset, first_row)
            start = max(start, first_row)
            if offset >= len(self.date_array):
                raise ValueError("No prices out of sample")
        entry_array, exit_array = simulate_trades(
            self._signal("buy", buy_level, freq_buy)[offset:],
            self._signal("sell", sell_level, freq_sell)[offset:],
        )
        entry_array, exit_array = entry_array + offset, exit_array + offset
        ret_strategy, trade_ret_array = strategy_return(
            entry_array,
            exit_array,
            self.high_array,
            self.low_array,
            cost_rate=self.cost_rate,
        )
        ret_buy_hold = buy_hold_return(
            self.high_array[start:], self.low_array[start:], self.cost_rate
        )
        return {
            "start": start,
            "entry_array": entry_array,
            "exit_array": exit_array,
            "trade_ret_array": trade_ret_array,
            "ret_strategy": ret_strategy,
            "ret_buy_hold": ret_buy_hold,
        }

    def trade_list(self, result_dict: dict) -> list[tuple[date, str, float]]:
        return _trade_list(
            result_dict["entry_array"],
            result_dict["exit_array"],
            self.date_array,
            self.high_array,
            self.low_array,
        )

    def summary_row(
        self,
        buy_level: float,
        freq_buy: Frequency,
        sell_level: float,
        freq_sell: Frequency,
    ) -> tuple[list, list[tuple[date, str, float]]]:
        result_dict = self.run(buy_level, freq_buy, sell_level, freq_sell)
        trade_list = self.trade_list(result_dict)
        if trade_list:
            n_trades = np.floor(len(trade_list) / 2)
            last_trade_date, last_trade_type, last_trade_price = trade_list[-1]
        else:
            n_trades = last_trade_date = last_trade_type = last_trade_price = None
        row_list = [
            freq_buy.name,
            buy_level,
            freq_sell.name,
            sell_level,
            result_dict["ret_strategy"],
            n_trades,
            last_trade_date,
            last_trade_type,
            last_trade_price,
            result_dict["ret_buy_hold"],
        ]
        return row_list, trade_list


def compute_ret(
    prices: pd.DataFrame, params: list[tuple[int, Frequency]]
) -> tuple[pd.DataFrame, list[tuple[date, str, float]]]:
    buy_level, freq_buy = params[0]
    sell_level, freq_sell = params[1]
    row_list, trade_list = RetDistributionBacktest(prices).summary_row(
        buy_level, freq_buy, sell_level, freq_sell
    )
    return pd.DataFrame([row_list], columns=RET_RESULT_COLUMN_LIST), trade_list


RET_LEVEL_MAX = 3
RET_LEVEL_STEP = 0.25
RET_FREQUENCY_LIST = [Frequency.MENSILE, Frequency.SETTIMANALE, Frequency.GIORNALIERA]


def parallel_computing_ret(
    min_buy_level: int,
    min_sell_level: int,
    prices: pd.DataFrame,
    progress_callback: ProgressCallback | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> pd.DataFrame:
    """Grid search for the returns-distribution strategy.

    z-scores and signals are computed once per (level, frequency); each
    combination then only runs the trade state machine.
    """
    buy_level_array = np.arange(min_buy_level, RET_LEVEL_MAX, RET_LEVEL_STEP)
    sell_level_array = np.arange(min_sell_level, RET_LEVEL_MAX, RET_LEVEL_STEP)
    buy_couple_list = [
        (level, frequency)
        for level in buy_level_array
        for frequency in RET_FREQUENCY_LIST
    ]
    sell_couple_list = [
        (level, frequency)
        for level in sell_level_array
        for frequency in RET_FREQUENCY_LIST
    ]
    #: Skip strategies where buy equals sell (same level and frequency)
    combination_list = [
        (buy_tuple, sell_tuple)
        for buy_tuple in buy_couple_list
        for sell_tuple in sell_couple_list
        if buy_tuple != sell_tuple
    ]

    engine_obj = RetDistributionBacktest(prices, cost_rate)
    update = progress_updater(len(combination_list), progress_callback)
    row_list_list = []
    for (buy_level, freq_buy), (sell_level, freq_sell) in combination_list:
        row_list, _ = engine_obj.summary_row(buy_level, freq_buy, sell_level, freq_sell)
        row_list_list.append(row_list)
        update()
    return pd.DataFrame(row_list_list, columns=RET_RESULT_COLUMN_LIST)


def wrapper_compute_ret(
    prices: pd.DataFrame, params: list[tuple[int, Frequency]]
) -> pd.DataFrame:
    results_df, _ = compute_ret(prices=prices, params=params)
    return results_df
