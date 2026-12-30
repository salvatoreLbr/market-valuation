import re
from datetime import date, timedelta

import pandas as pd

from market_valuation.portfolio_management.instrument import Instrument


class Portfolio:
    def __init__(self, id: int, portfolio_name: str) -> None:
        self.id = id
        self.portfolio_name = portfolio_name
        self.constituents: list[Instrument] = []
        self.weight_costituents = {}

    def add_instrument(self, instrument: Instrument) -> list[Instrument]:
        """Add instrument to portfolio."""
        check_instrument = [x for x in self.constituents if x.id == instrument.id]
        if len(check_instrument) > 0:
            raise Exception("!!! Instrument already present in portfolio")

        return self.constituents.append(instrument)

    def remove_instrument(self, instrument: Instrument) -> list[Instrument]:
        """Remove instrument from portfolio."""
        check_instrument = [x for x in self.constituents if x.id == instrument.id]
        if len(check_instrument) == 0:
            raise Exception("!!! Instrument not present in portfolio")

        return self.constituents.remove(instrument)

    def compute_performance(
        self,
        operations: dict[int, dict[date, dict[str, int | float | str]]],
        instruments_prices: dict[int, dict[date, float]],
    ):
        value_instruments: dict[int, dict[str, dict[date, dict[str, float]]]] = {}
        list_date = []
        for instrument in self.constituents:
            if instrument.id not in operations:
                raise Exception("!!! Instrument not present in operations dict")
            if instrument.id not in instruments_prices:
                raise Exception("!!! Instrument not present in instruments_prices dict")
            # Get info from input
            operation = operations[instrument.id]
            instrument_prices = instruments_prices[instrument.id]
            instrument.compute_values_and_performances(operation, instrument_prices)
            value_instruments[instrument.id] = {
                "instrument_cash_value": instrument.instrument_cash_value,
                "init_ctrv_instrument": instrument.init_ctrv_instrument,
                "invested_capital": instrument.invested_capital,
            }
            list_date.extend(list(instrument.instrument_cash_value.keys()))

        # Get unique date value
        list_date = list(set(list_date))

        # Sum instrument value and cash and init_ctrv instrument and invested_capital
        value_df = pd.DataFrame(list_date, columns=["date"])
        value_df = value_df.sort_values(by="date").reset_index(drop=True)
        init_ctrv_df = value_df.copy()
        inv_cap_df = value_df.copy()
        ptf_wgt_df = value_df.copy()
        for id_instrument, value in value_instruments.items():
            # instrument and cash value
            instrument_cash_value_df = pd.DataFrame.from_dict(
                value["instrument_cash_value"], orient="index"
            ).reset_index()
            instrument_cash_value_df.columns = ["date", "instrument", "cash"]
            value_df = value_df.merge(instrument_cash_value_df, how="left", on=["date"])
            # init ctrv
            init_ctrv_instrument_df = pd.DataFrame.from_dict(
                value["init_ctrv_instrument"], orient="index"
            ).reset_index()
            init_ctrv_instrument_df.columns = ["date", "instrument"]
            init_ctrv_df = init_ctrv_df.merge(
                init_ctrv_instrument_df, how="left", on=["date"]
            )
            # invested capital
            invested_capital_df = pd.DataFrame.from_dict(
                value["invested_capital"], orient="index"
            ).reset_index()
            invested_capital_df.columns = ["date", "capital"]
            inv_cap_df = inv_cap_df.merge(invested_capital_df, how="left", on=["date"])
            # Dataframe for ptf weight
            wgt_df = pd.DataFrame.from_dict(
                value["instrument_cash_value"], orient="index"
            ).reset_index()
            wgt_df.columns = ["date", "id_" + str(id_instrument), "cash"]
            ptf_wgt_df = ptf_wgt_df.merge(wgt_df, how="left", on=["date"])

        # Fill na
        value_df = value_df.fillna(0)
        init_ctrv_df = init_ctrv_df.fillna(0)
        inv_cap_df = inv_cap_df.fillna(0)
        ptf_wgt_df = ptf_wgt_df.fillna(0)

        # Compute total instrument and cash
        cols_instruments = [
            x for x in value_df.columns if re.search("^instrument", x) is not None
        ]
        cols_cash = [x for x in value_df.columns if re.search("^cash", x) is not None]
        cols_capital = [
            x for x in inv_cap_df.columns if re.search("^capital", x) is not None
        ]
        value_df["total_instrument"] = value_df.loc[:, cols_instruments].sum(axis=1)
        value_df["total_cash"] = value_df.loc[:, cols_cash].sum(axis=1)
        init_ctrv_df["total_init_ctrv"] = init_ctrv_df.loc[:, cols_instruments].sum(
            axis=1
        )
        inv_cap_df["total_invested_capital"] = inv_cap_df.loc[:, cols_capital].sum(
            axis=1
        )
        ptf_wgt_df["total_cash"] = ptf_wgt_df.loc[:, cols_cash].sum(axis=1)

        # Drop intermediate cols
        value_df = value_df.drop(labels=cols_cash, axis=1)
        value_df = value_df.drop(labels=cols_instruments, axis=1)
        init_ctrv_df = init_ctrv_df.drop(labels=cols_instruments, axis=1)
        inv_cap_df = inv_cap_df.drop(labels=cols_capital, axis=1)
        ptf_wgt_df = ptf_wgt_df.drop(labels=cols_cash, axis=1)

        # Compute percentage wgt
        cols_name = list(ptf_wgt_df.columns)
        cols_name_filtered = list(set(cols_name) - set(["date"]))
        cols_name_modified = ["perc_" + x for x in cols_name_filtered]
        cols_name.extend(cols_name_modified)
        i = 1
        for cols in cols_name_modified:
            col_numerator = cols.replace("perc_", "")
            ptf_wgt_df.loc[:, cols] = (
                ptf_wgt_df.loc[:, col_numerator].values
                / ptf_wgt_df.loc[:, cols_name_filtered].sum(axis=1).values
            )
            i += 1
        # Update self.weight_costituents
        date_df = ptf_wgt_df.date.values
        for key in value_instruments:
            col = [
                x
                for x in ptf_wgt_df.columns
                if re.search("^perc_id_" + str(key) + "$", x) is not None
            ][0]
            wgt_key = ptf_wgt_df[col].values
            self.weight_costituents[key] = dict(zip(date_df, wgt_key))
        perc_total_cash = ptf_wgt_df["perc_total_cash"].values
        self.weight_costituents["cash"] = dict(zip(date_df, perc_total_cash))

        # Create final tables (performance and norm_series)
        final_table = value_df.copy()
        final_table = final_table.merge(init_ctrv_df, how="left", on=["date"])
        final_table = final_table.merge(inv_cap_df, how="left", on=["date"])
        final_table["perf_ptf"] = (
            final_table.total_instrument / final_table.total_init_ctrv - 1
        )
        final_table["perf_strategy"] = (
            final_table.total_instrument + final_table.total_cash
        ) / final_table.total_invested_capital - 1

        day_before_first = final_table.date[0] + timedelta(days=-1)
        list_date.append(day_before_first)
        norm_series = pd.DataFrame(list_date, columns=["date"])
        norm_series = norm_series.sort_values(by="date").reset_index(drop=True)
        norm_series_ptf = [100]
        norm_series_ptf.extend(list(100 + final_table.perf_ptf.values * 100))
        norm_series_strategy = [100]
        norm_series_strategy.extend(list(100 + final_table.perf_strategy.values * 100))
        norm_series["norm_series_perf_ptf"] = norm_series_ptf
        norm_series["norm_series_perf_strategy"] = norm_series_strategy

        return final_table, norm_series, self.weight_costituents
