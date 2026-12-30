from datetime import date, datetime

import numpy as np
import pandas as pd

from market_valuation.company import Company
from market_valuation.db.gateway import Gateway
from market_valuation.info_provider.get_damodaran_infos import GetDamodaranInfo
from market_valuation.instrument import Frequency
from market_valuation.montecarlo_engine import MonteCarloEngine
from market_valuation.progress import (
    MessageCallback,
    ProgressCallback,
    print_message,
)
from market_valuation.single_name.analysis_functions import (
    FundamentalAnalysis,
    TechnicalAnalysis,
    compute_ev,
    parallel_computing_ret,
    parallel_computing_rsi_mfi,
)
from market_valuation.single_name.backtest_engine import (
    TRAIN_FRACTION,
    TRANSACTION_COST_RATE,
    buy_hold_return,
    train_size,
)
from market_valuation.single_name.elliot_waves import (
    compute_elliott_waves,
    compute_out_of_sample,
    parallel_compute_elliott_waves,
)
from market_valuation.single_name.utils import (
    OutOfSamplePerformance,
    compute_trades_and_performance,
    compute_trades_and_performance_distribution_analysis,
    unique_sessions,
)


def out_of_sample_record(
    performance_dict: dict[str, OutOfSamplePerformance | None],
    start_date: date | None = None,
) -> dict:
    """Database columns of the out-of-sample results, by strategy suffix
    (``RSI``, ``MFI``, ``RET``, ``EW``); they share the start date.

    ``start_date`` is kept even without results: a price history that is
    temporarily too short must not erase the split of the saved parameters.
    """
    record_dict = {"oosStartDate": start_date, "retBuyHoldOOS": None}
    for suffix, performance_obj in performance_dict.items():
        is_available = performance_obj is not None
        record_dict[f"retStrategyOOS{suffix}"] = (
            performance_obj.ret_strategy if is_available else None
        )
        record_dict[f"nTradeOOS{suffix}"] = (
            performance_obj.n_trade if is_available else None
        )
        if is_available:
            record_dict["oosStartDate"] = performance_obj.start_date
            record_dict["retBuyHoldOOS"] = performance_obj.ret_buy_hold
    return record_dict


class BackTesting:
    def __init__(
        self,
        company: Company,
        data_gateway: Gateway,
        period: str | None = "max",
        interval: str | None = "1d",
        user_id: int | None = None,
        prices_df: pd.DataFrame | None = None,
        progress_callback: ProgressCallback | None = None,
        message_callback: MessageCallback | None = None,
        cost_rate: float = TRANSACTION_COST_RATE,
        train_fraction: float = TRAIN_FRACTION,
    ):
        """Orchestrates the strategies of one company.

        No UI or DB code here: results are saved through ``data_gateway``,
        progress and messages go to the callbacks (tqdm and ``print`` by
        default).

        The parameters are chosen on the first ``train_fraction`` of the
        prices only; the rest measures them out of sample. Trades, signals
        and total returns use the whole history with those parameters.
        Every buy and sell costs ``cost_rate`` of its value.
        """
        self.cost_rate = cost_rate
        self.train_fraction = train_fraction
        self.company = company
        self.progress_callback = progress_callback
        self.message_callback = message_callback or print_message
        self.data_gateway = data_gateway
        self.period = period
        self.interval = interval
        #: Prices for technical analysis: given by the caller or downloaded
        # lazily on first use (the fair value computation doesn't need them)
        self._prices_df = None if prices_df is None else unique_sessions(prices_df)
        # Parameters for technical analysis
        self.min_days = 14
        self.min_buy_level = 20
        self.min_sell_level = 54
        self.user_id = user_id

    @property
    def prices_analysis(self) -> pd.DataFrame:
        if self._prices_df is None:
            self._prices_df = unique_sessions(
                self.company.get_historical_prices(
                    period=self.period, interval=self.interval
                )
            )
        return self._prices_df

    @property
    def train_prices_df(self) -> pd.DataFrame:
        """Prices used to choose the parameters."""
        n_train = train_size(len(self.prices_analysis), self.train_fraction)
        return self.prices_analysis.iloc[:n_train].reset_index(drop=True)

    @property
    def oos_start_date(self):
        """First session not used to choose the parameters."""
        n_train = train_size(len(self.prices_analysis), self.train_fraction)
        return self.prices_analysis["date"].iloc[n_train]

    @property
    def max_days(self) -> int:
        """Longest indicator window: it has to fit in the training prices."""
        return min(260, len(self.train_prices_df))

    def compute_simulated_ev(self, currency: str | None = "EUR") -> dict:
        """Fair value from a DCF with Monte Carlo simulated revenues.

        - Revenues follow a GBM with yearly steps (dt = 1, 3 years), expected
          growth equal to the mean yearly growth r of the last 4 revenues
          (drift log(1 + r)) and
          volatility equal to the annualized weekly volatility of the stock
          price (model choice: a proxy of the business uncertainty).
        - EV of each path = PV(FCFF) + PV(TV); fair EV = mean over paths.
        - Price per share = (EV - net debt) / shares outstanding.
        """
        #: Get prices
        prices_df = self.company.get_historical_prices(period="5y", interval="1wk")
        first_price = prices_df.loc[prices_df.index[0], "high"]
        first_date = prices_df.loc[prices_df.index[0], "date"]
        last_price = prices_df.loc[prices_df.index[-1], "low"]
        last_date = prices_df.loc[prices_df.index[-1], "date"]
        close_series = prices_df.loc[:, "close"].ffill()
        returns_series = (close_series / close_series.shift(1) - 1).dropna()
        sigma = returns_series.std() * np.sqrt(52)
        last_close = close_series.iloc[-1]

        #: Get company's info
        info_obj = self.company.get_info()
        shares_outstanding = info_obj.shares_outstanding
        float_shares = info_obj.float_shares
        #: Get name
        ticker_infos_df = self.company.find_ticker(company=self.company.ticker)
        if not ticker_infos_df.empty:
            short_name = ticker_infos_df.loc[0, "shortname"]
        else:
            short_name = ""

        #: Get input from excel (equity risk premium and wacc's element)
        erp_crp_tx_df = GetDamodaranInfo().get_erp_crp_tax_rate()
        debt_cost_df = GetDamodaranInfo().get_debt_cost()

        #: Compute EV
        ev_engine_obj = FundamentalAnalysis(
            erp_crp_tx_df=erp_crp_tx_df,
            debt_cost_df=debt_cost_df,
            company=self.company,
            currency=currency,
        )
        tax_rate = ev_engine_obj.get_tax_rate()
        #: Market value of equity (millions, as the balance sheet)
        market_equity = (
            last_close * shares_outstanding
            if shares_outstanding > 0 and np.isfinite(last_close)
            else None
        )
        wacc = ev_engine_obj.compute_wacc(
            tax_rate=tax_rate, market_equity=market_equity
        )
        net_debt = ev_engine_obj.net_debt

        def price_from_ev(ev: float) -> float:
            """Equity bridge: (EV - net debt) / shares outstanding."""
            return (ev - net_debt) / shares_outstanding if shares_outstanding > 0 else 0

        #: Get elements for simulation
        simulation_element_dict, balance_info_ev_dict = (
            ev_engine_obj.get_simulation_element()
        )

        #: Compute EV with official balance sheet infos
        id_run_ev = datetime.now().strftime("%Y%m%d%H%M%S")
        #: Only years with a valid revenue (positive, finite): the terminal
        # value is then based on the latest valid revenue. With fewer than 3
        # valid years the historical EV is skipped (no per-year rows saved),
        # the simulated fair value below is still computed.
        valid_revenues_list = [
            rev
            for rev in ev_engine_obj.revenues_list
            if np.isfinite(rev[1]) and rev[1] > 0
        ]
        if len(valid_revenues_list) >= 3:
            revenues_array = np.array([rev[1] for rev in valid_revenues_list])
            ev_initial, cashflows_initial_list = compute_ev(
                simulation_element=simulation_element_dict,
                tax_rate=tax_rate,
                wacc=wacc,
                revenues=revenues_array,
            )
            price_from_actual_ev = price_from_ev(ev_initial)
            depreciation_dict = dict(balance_info_ev_dict["depreciation_list"])
            current_assets_dict = dict(balance_info_ev_dict["attivo_a_breve"])
            current_liabilities_dict = dict(balance_info_ev_dict["passivo_a_breve"])
            data_simulation_ev_dict_list = []
            for i, cashflow_init_dict in enumerate(cashflows_initial_list):
                year = valid_revenues_list[i][0]
                cashflow_init_dict["ticker"] = self.company.ticker
                cashflow_init_dict["name"] = short_name
                cashflow_init_dict["year"] = year
                cashflow_init_dict["depreciation"] = depreciation_dict.get(year, 0)
                cashflow_init_dict["currentAssets"] = current_assets_dict.get(year, 0)
                cashflow_init_dict["currentLiabilities"] = current_liabilities_dict.get(
                    year, 0
                )
                cashflow_init_dict["wacc"] = wacc
                cashflow_init_dict["ev"] = ev_initial
                cashflow_init_dict["sharesOutstanding"] = shares_outstanding
                cashflow_init_dict["stockPrice"] = price_from_actual_ev
                cashflow_init_dict["idRunEv"] = id_run_ev
                data_simulation_ev_dict_list.append(cashflow_init_dict)

            #: Save economic infos in db
            self.data_gateway.save_data_simulation_ev_list(data_simulation_ev_dict_list)

        #: Yearly revenue growth of the last 4 years (3 growth rates); pairs
        # with a zero or negative revenue are skipped (missing data)
        last_revenues_array = np.array(
            [rev[1] for rev in ev_engine_obj.revenues_list[-4:]], dtype=float
        )
        valid_pair_array = (last_revenues_array[1:] > 0) & (
            last_revenues_array[:-1] > 0
        )
        growth_revenues_array = (
            last_revenues_array[1:][valid_pair_array]
            / last_revenues_array[:-1][valid_pair_array]
            - 1
        )
        r = float(np.mean(growth_revenues_array)) if len(growth_revenues_array) else 0.0
        initial_value = simulation_element_dict["revenue_t"]
        #: GBM drift = log(1 + r), so that E[revenue_t] = revenue_0 * (1 + r)^t
        simulated_revenues_array = MonteCarloEngine(
            initial_value=initial_value,
            r=float(np.log1p(r)),
            q=0,
            sigma=sigma,
            dt=1,
            n_steps=3,
            n_paths=1000,
        ).simulate()

        #: EV of every path (vectorized) and fair EV as their mean
        ev_array, _ = compute_ev(
            simulation_element=simulation_element_dict,
            tax_rate=tax_rate,
            wacc=wacc,
            revenues=simulated_revenues_array,
        )
        mean_ev = float(np.mean(ev_array))

        #: Fair prices: from Yahoo's EV and from the simulated EV
        enterprise_value = info_obj.enterprise_value
        price_computed_from_yahoo_info = price_from_ev(enterprise_value)
        price_from_simulated_ev = price_from_ev(mean_ev)
        enterprise_to_revenue = info_obj.enterprise_to_revenue
        forward_p_e = info_obj.forward_pe
        yearly_change = info_obj.yearly_change

        #: Suggestion from the computed EV valuation
        suggestion_computed_ev = (
            "buy" if price_from_simulated_ev > last_price else "sell"
        )

        #: Suggestion from the forward P/E (heuristic: benchmark P/E = 20)
        try:
            forward_p_e = float(forward_p_e)
        except TypeError, ValueError:
            forward_p_e = np.nan
        if not np.isfinite(forward_p_e) or forward_p_e <= 0:
            forward_p_e = None
            suggestion_from_p_e = "no available infos"
        elif forward_p_e < 20 or r > (forward_p_e - 20) / 20:
            suggestion_from_p_e = "buy"
        else:
            suggestion_from_p_e = "sell"

        strategy_dict = {
            "idRunEv": id_run_ev,
            "userId": self.user_id,
            "ticker": self.company.ticker,
            "shortName": short_name,
            "analysisDate": datetime.today(),
            "firstDatePrice": first_date,
            "firstPrice": first_price,
            "lastDatePrice": last_date,
            "lastPrice": round(last_price, 2),
            "wacc": wacc,
            "revenueT": initial_value,
            "costsRatio": simulation_element_dict["costs_ratio"],
            "capexRatio": simulation_element_dict["capex_ratio"],
            "creditRatio": simulation_element_dict["credit_ratio"],
            "payablesRatio": simulation_element_dict["payables_ratio"],
            "ccnT": simulation_element_dict["ccn_t"],
            "depreciation": simulation_element_dict["depreciation"],
            "enterpriseValue": enterprise_value,
            "sharesOutstanding": shares_outstanding,
            "floatingShares": float_shares,
            "enterpriseToRevenue": enterprise_to_revenue,
            "priceYahooEV": round(price_computed_from_yahoo_info, 2),
            "priceFromComputedEV": round(price_from_simulated_ev, 2),
            "strategyFromEV": suggestion_computed_ev,
            "pe": forward_p_e,
            "forwardPe": round(forward_p_e, 2) if forward_p_e is not None else None,
            "strategyFromPe": suggestion_from_p_e,
            "currency": currency,
        }

        #: Save output
        self.data_gateway.save_strategy_ev_info(strategy_dict)
        strategy_dict["mean_ret_revenues"] = str(round(r * 100, 2)) + "%"
        strategy_dict["yearly_change"] = str(round(yearly_change, 2)) + "%"

        return strategy_dict

    def backtesting_rsi_mfi_strategy(self):
        # Compute ret buy&hold
        first_price = self.prices_analysis.loc[self.prices_analysis.index[0], "high"]
        first_date = self.prices_analysis.loc[self.prices_analysis.index[0], "date"]
        last_price = self.prices_analysis.loc[self.prices_analysis.index[-1], "low"]
        last_date = self.prices_analysis.loc[self.prices_analysis.index[-1], "date"]
        if isinstance(last_date, datetime):
            last_date = last_date.date()
        if isinstance(first_date, datetime):
            first_date = first_date.date()
        ret_buy_hold = buy_hold_return(
            self.prices_analysis["high"].to_numpy(float),
            self.prices_analysis["low"].to_numpy(float),
            self.cost_rate,
        )
        n_days_series = (last_date - first_date).days

        # Back-testing RSI
        self.message_callback("Backtesting RSI..")
        iteration_el = range(self.min_days, self.max_days, 3)
        days_list = [x for x in iteration_el]
        #: Parallel computing for RSI
        results_df = parallel_computing_rsi_mfi(
            indicator="rsi",
            min_buy_level=self.min_buy_level,
            min_sell_level=self.min_sell_level,
            prices=self.train_prices_df,
            days_list=days_list,
            progress_callback=self.progress_callback,
            cost_rate=self.cost_rate,
        )
        results_df = results_df.sort_values(
            by=["ret_strategy", "buy_sell_levels"], ascending=[False, True]
        ).reset_index(drop=True)
        #: Get best strategy with RSI indicator
        days_strategy_rsi = int(results_df.loc[0, "days"])
        buy_level_rsi = int(str(results_df.loc[0, "buy_sell_levels"])[:2])
        sell_level_rsi = int(str(results_df.loc[0, "buy_sell_levels"])[-2:])
        #: Compute rsi series for best strategy
        rsi_results_df = TechnicalAnalysis(self.prices_analysis).compute_rsi(
            days_strategy_rsi
        )
        performance_obj = compute_trades_and_performance(
            prices_analysis=self.prices_analysis,
            mfi_rsi_results_df=rsi_results_df,
            buy_level=buy_level_rsi,
            sell_level=sell_level_rsi,
            oos_start_date=self.oos_start_date,
            cost_rate=self.cost_rate,
        )
        max_strategy_ret_rsi = performance_obj.ret_strategy
        oos_rsi_obj = performance_obj.out_of_sample
        trade_rsi_list = performance_obj.trade_list
        n_trade_rsi = performance_obj.n_trade
        last_rsi = performance_obj.last_value
        last_trade_date_rsi = performance_obj.last_trade_date
        suggestion_rsi = performance_obj.suggestion
        ret_rsi_list = performance_obj.ret_list
        mean_ret_rsi = performance_obj.mean_ret
        mean_days_rsi = performance_obj.mean_days

        #: Back-testing MFI
        self.message_callback("Backtesting MFI..")
        #: Parallel computing for MFI
        results_df = parallel_computing_rsi_mfi(
            indicator="mfi",
            min_buy_level=self.min_buy_level,
            min_sell_level=self.min_sell_level,
            prices=self.train_prices_df,
            days_list=days_list,
            progress_callback=self.progress_callback,
            cost_rate=self.cost_rate,
        )
        results_df = results_df.sort_values(
            by=["ret_strategy"], ascending=False
        ).reset_index(drop=True)
        #: Get best strategy with MFI indicator
        days_strategy_mfi = int(results_df.loc[0, "days"])
        buy_level_mfi = int(str(results_df.loc[0, "buy_sell_levels"])[:2])
        sell_level_mfi = int(str(results_df.loc[0, "buy_sell_levels"])[-2:])
        #: Compute mfi series for best strategy
        mfi_results_df = TechnicalAnalysis(self.prices_analysis).compute_mfi(
            days_strategy_mfi
        )
        performance_obj = compute_trades_and_performance(
            prices_analysis=self.prices_analysis,
            mfi_rsi_results_df=mfi_results_df,
            buy_level=buy_level_mfi,
            sell_level=sell_level_mfi,
            oos_start_date=self.oos_start_date,
            cost_rate=self.cost_rate,
        )
        max_strategy_ret_mfi = performance_obj.ret_strategy
        oos_mfi_obj = performance_obj.out_of_sample
        trade_mfi_list = performance_obj.trade_list
        n_trade_mfi = performance_obj.n_trade
        last_mfi = performance_obj.last_value
        last_trade_date_mfi = performance_obj.last_trade_date
        suggestion_mfi = performance_obj.suggestion
        ret_mfi_list = performance_obj.ret_list
        mean_ret_mfi = performance_obj.mean_ret
        mean_days_mfi = performance_obj.mean_days

        # Create dict_strategies for saving its
        short_name = self.company.find_ticker(company=self.company.ticker).loc[
            0, "shortname"
        ]
        analysis_date = datetime.today()
        dict_strategy = {
            "userId": self.user_id,
            "ticker": self.company.ticker,
            "shortName": short_name,
            "analysisDate": analysis_date,
            "firstDatePrice": first_date,
            "firstPrice": first_price,
            "lastDatePrice": last_date,
            "lastPrice": last_price,
            "interval": self.interval,
            "period": self.period,
            "retBuyHold": ret_buy_hold,
            "nDays": n_days_series,
            "daysRSI": days_strategy_rsi,
            "buyLevelRSI": buy_level_rsi,
            "sellLevelRSI": sell_level_rsi,
            "maxStrategyRetRSI": max_strategy_ret_rsi,
            "lastRSI": last_rsi,
            "suggestionRSI": suggestion_rsi,
            "lastDateTradeRSI": last_trade_date_rsi,
            "nTradeRSI": n_trade_rsi,
            "meanRetRSI": mean_ret_rsi,
            "meanDaysRSI": mean_days_rsi,
            "daysMFI": days_strategy_mfi,
            "buyLevelMFI": buy_level_mfi,
            "sellLevelMFI": sell_level_mfi,
            "maxStrategyRetMFI": max_strategy_ret_mfi,
            "lastMFI": last_mfi,
            "suggestionMFI": suggestion_mfi,
            "lastDateTradeMFI": last_trade_date_mfi,
            "nTradeMFI": n_trade_mfi,
            "meanRetMFI": mean_ret_mfi,
            "meanDaysMFI": mean_days_mfi,
            **out_of_sample_record({"RSI": oos_rsi_obj, "MFI": oos_mfi_obj}),
        }

        #: Save strategy info output
        self.data_gateway.save_strategy_rsi_mfi_info(dict_strategy)

        #: Save trade infos
        trade_rsi_df = pd.DataFrame(
            trade_rsi_list, columns=["tradeDate", "trade", "tradePrice"]
        )
        trade_rsi_df["indicator"] = "RSI"
        trade_mfi_df = pd.DataFrame(
            trade_mfi_list, columns=["tradeDate", "trade", "tradePrice"]
        )
        trade_mfi_df["indicator"] = "MFI"
        trade_df = pd.concat([trade_rsi_df, trade_mfi_df], axis=0).reset_index(
            drop=True
        )
        trade_df["analysisDate"] = analysis_date
        trade_df["ticker"] = self.company.ticker
        trade_df["shortName"] = short_name
        trade_list_dict = trade_df.to_dict("records")
        self.data_gateway.save_trades_list(trade_list_dict)

        #: Append info for front-end
        trading_strategy_dict = {
            "retBuyHold": dict_strategy["retBuyHold"],
            "ret_rsi": [str(round(ret * 100, 2)) + "%" for ret in ret_rsi_list],
            "days_rsi": days_strategy_rsi,
            "buyLevelRSI": dict_strategy["buyLevelRSI"],
            "sellLevelRSI": dict_strategy["sellLevelRSI"],
            "maxStrategyRetRSI": dict_strategy["maxStrategyRetRSI"],
            "meanRetRSI": dict_strategy["meanRetRSI"],
            "meanDaysRSI": dict_strategy["meanDaysRSI"],
            "nTradeRSI": dict_strategy["nTradeRSI"],
            "suggestion_rsi": suggestion_rsi,
            "ret_mfi": [str(round(ret * 100, 2)) + "%" for ret in ret_mfi_list],
            "days_mfi": days_strategy_mfi,
            "buyLevelMFI": dict_strategy["buyLevelMFI"],
            "sellLevelMFI": dict_strategy["sellLevelMFI"],
            "maxStrategyRetMFI": dict_strategy["maxStrategyRetMFI"],
            "meanRetMFI": dict_strategy["meanRetMFI"],
            "meanDaysMFI": dict_strategy["meanDaysMFI"],
            "nTradeMFI": dict_strategy["nTradeMFI"],
            "suggestion_mfi": suggestion_mfi,
            "trade_rsi_list": trade_rsi_list,
            "trade_mfi_list": trade_mfi_list,
        }

        return trading_strategy_dict

    def backtesting_distribution_ret_strategy(self):
        prices = self.prices_analysis
        self.message_callback("Backtesting returns distribution..")
        batch_results_df = parallel_computing_ret(
            min_buy_level=-2.75,
            min_sell_level=-2.75,
            prices=self.train_prices_df,
            progress_callback=self.progress_callback,
            cost_rate=self.cost_rate,
        )
        batch_results_df = batch_results_df.sort_values(
            by=["ret_strategy"], ascending=False
        ).reset_index(drop=True)
        freq_buy = batch_results_df["frequency_buy"].values[0]
        buy_level = batch_results_df["buy_level"].values[0]
        freq_sell = batch_results_df["frequency_sell"].values[0]
        sell_level = batch_results_df["sell_level"].values[0]

        #: Set vars
        analysis_date = datetime.today()
        short_name = self.company.find_ticker(company=self.company.ticker).loc[
            0, "shortname"
        ]

        #: Compute trades
        params = [
            (buy_level, Frequency[freq_buy]),
            (sell_level, Frequency[freq_sell]),
        ]
        performance_obj = compute_trades_and_performance_distribution_analysis(
            prices_analysis=prices,
            params=params,
            oos_start_date=self.oos_start_date,
            cost_rate=self.cost_rate,
        )
        #: Fractions, like the other strategies
        ret_buy_hold = performance_obj.ret_buy_hold
        ret_strategy = performance_obj.ret_strategy
        n_trades = performance_obj.n_trades
        last_trade_date = performance_obj.last_trade_date
        last_trade_type = performance_obj.last_trade_type
        last_trade_price = (
            round(performance_obj.last_trade_price, 2)
            if performance_obj.last_trade_price is not None
            else None
        )
        #: Update infos about distribution strategy
        trade_df = pd.DataFrame(
            performance_obj.trade_list, columns=["tradeDate", "trade", "tradePrice"]
        )
        trade_df["indicator"] = "RET"
        trade_df["analysisDate"] = analysis_date
        trade_df["ticker"] = self.company.ticker
        trade_df["shortName"] = short_name
        trade_list_dict = trade_df.to_dict("records")
        self.data_gateway.save_trades_list(trade_list_dict)

        #: Save results strategy
        dict_strategy = {
            "ticker": self.company.ticker,
            "shortName": short_name,
            "analysisDate": analysis_date,
            "buyLevel": buy_level,
            "buyFrequency": freq_buy,
            "sellLevel": sell_level,
            "sellFrequency": freq_sell,
            "retStrategy": ret_strategy,
            "nTrades": n_trades,
            "suggestion": last_trade_type,
            "lastTradeDate": last_trade_date,
            "lastTradePrice": last_trade_price,
            **out_of_sample_record({"RET": performance_obj.out_of_sample}),
        }
        self.data_gateway.save_strategy_ret_dist(dict_strategy)

        #: Output trading_strategy_dict
        trading_strategy_dict = {
            "ret_buy_hold": ret_buy_hold,
            "ret_strategy": ret_strategy,
            "freq_buy": freq_buy,
            "buy_level": buy_level,
            "freq_sell": freq_sell,
            "sell_level": sell_level,
            "n_trades": n_trades,
            "last_trade_date": last_trade_date,
            "last_trade_type": last_trade_type,
            "last_trade_price": last_trade_price,
        }

        return trading_strategy_dict

    def backtesting_elliott_waves_strategy(self):
        # Compute statistics of prices series used for backtesting
        first_price = self.prices_analysis.loc[self.prices_analysis.index[0], "high"]
        first_date = self.prices_analysis.loc[self.prices_analysis.index[0], "date"]
        last_price = self.prices_analysis.loc[self.prices_analysis.index[-1], "low"]
        last_date = self.prices_analysis.loc[self.prices_analysis.index[-1], "date"]
        if isinstance(last_date, datetime):
            last_date = last_date.date()
        if isinstance(first_date, datetime):
            first_date = first_date.date()
        n_days_series = (last_date - first_date).days

        #: Backtesting with parallel computing
        prices_df = self.prices_analysis
        batch_results_df = parallel_compute_elliott_waves(
            ticker=self.company.ticker,
            prices_df=self.train_prices_df,
            progress_callback=self.progress_callback,
            cost_rate=self.cost_rate,
        )
        if batch_results_df.shape[0] > 0:
            batch_results_df = batch_results_df.sort_values(
                by=["ret_strategy"], ascending=False
            ).reset_index(drop=True)
            #: Set vars
            analysis_date = datetime.today()
            short_name = self.company.find_ticker(company=self.company.ticker).loc[
                0, "shortname"
            ]
            window_peak_through = int(batch_results_df.iloc[0]["window_peak_through"])
            percEndOfTargetWave2 = batch_results_df.iloc[0]["perc_end_of_target_wave_2"]
            percEndOfTargetWave4 = batch_results_df.iloc[0]["perc_end_of_target_wave_4"]
            horizonDistribution = batch_results_df.iloc[0]["horizon_distribution"]

            combination = [
                window_peak_through,
                percEndOfTargetWave2,
                percEndOfTargetWave4,
                horizonDistribution,
            ]
            #: Whole history and out of sample, with the chosen parameters
            results_df, trade_info = compute_elliott_waves(
                ticker=self.company.ticker,
                prices_df=prices_df,
                combinations=combination,
                cost_rate=self.cost_rate,
            )
            out_of_sample_obj = compute_out_of_sample(
                prices_df, combination, self.oos_start_date, self.cost_rate
            )

            #: Save strategy info in db
            dict_strategy = {
                "userId": self.user_id,
                "ticker": self.company.ticker,
                "shortName": short_name,
                "analysisDate": analysis_date,
                "firstDatePrice": first_date,
                "firstPrice": first_price,
                "lastDatePrice": last_date,
                "lastPrice": last_price,
                "interval": self.interval,
                "period": self.period,
                "nDays": n_days_series,
                "retBuyHold": results_df.iloc[0]["ret_buy_hold"],
                "window_peak_through": window_peak_through,
                "percEndOfTargetWave2": percEndOfTargetWave2,
                "percEndOfTargetWave3": None,
                "percEndOfTargetWave4": percEndOfTargetWave4,
                "percEndOfTargetWave5": None,
                "horizonDistribution": horizonDistribution,
                "maxStrategyRetEW": results_df.iloc[0]["ret_strategy"],
                "suggestionEW": results_df.iloc[0]["suggestion_ew"],
                "lastDateTradeEW": results_df.iloc[0]["last_trade_date_ew"],
                "nTradeEW": int(results_df.iloc[0]["n_trade"]),
                "meanRetEW": results_df.iloc[0]["mean_ret_ew"],
                "meanDaysEW": results_df.iloc[0]["mean_days_ew"],
                **out_of_sample_record({"EW": out_of_sample_obj}),
            }
            self.data_gateway.save_strategy_elliott_waves(dict_strategy)

            trade_df = pd.DataFrame(
                trade_info, columns=["tradeDate", "trade", "tradePrice"]
            )
            trade_df["indicator"] = "EW"
            trade_df["analysisDate"] = analysis_date
            trade_df["ticker"] = self.company.ticker
            trade_df["shortName"] = short_name
            trade_list_dict = trade_df.to_dict("records")
            self.data_gateway.save_trades_list(trade_list_dict)

        else:
            self.message_callback("No results from backtesting")
            dict_strategy = {}
        return dict_strategy
