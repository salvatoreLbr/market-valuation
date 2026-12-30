from datetime import date

# from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st

freq_dict = {
    "daily": 252,
    "weekly": 52,
    "monthly": 12,
}


class Stats:
    def __init__(self) -> None:
        pass

    def compute_returns(
        self, df: pd.DataFrame, first_cols_date: bool, col_price: str
    ) -> pd.DataFrame:
        """Function for computing returns given a df dataframe.

        Args:
            - df: pandas dataframe
            - first_cols_date: flag for removing cols with date
            - col_price: name of col where to compute returns

        Returns:
            pandas dataframe with returns column
        """
        cols_name = list(df.columns)
        if first_cols_date:
            cols_name.remove(cols_name[0])
        for col in list(col_price):
            df["ret_" + str(col)] = df[col] / df[col].shift(1) - 1

        return df

    def compute_historic_volatility_ptf(
        self,
        wgt: dict[int | str, dict[date, float]],
        prices: dict[int, dict[date, float]],
        frequency=["daily", "weekly", "monthly"],
    ):
        """Function for computing volatility portfolio"""
        wgt_ptf_df = pd.DataFrame.from_dict(wgt).reset_index()
        cols_name_wgt = list(wgt_ptf_df.columns)
        cols_name_wgt.remove("index")
        prices_ptf_df = (
            pd.DataFrame.from_dict(prices)
            .reset_index()
            .dropna(axis=0)
            .reset_index(drop=True)
        )
        returns_df = (
            self.compute_returns(prices_ptf_df, True)
            .dropna(axis=0)
            .reset_index(drop=True)
        )
        returns_df["ret_cash"] = 0
        cols_name_ret = list(returns_df.columns)
        cols_name_ret = [x for x in cols_name_ret if (isinstance(x, str))]
        cols_name_ret = [x for x in cols_name_ret if x[:4] == "ret_"]
        hist_volatility_ptf = wgt_ptf_df.copy()
        hist_volatility_ptf["hist_vola"] = 0
        for i in range(wgt_ptf_df.shape[0]):
            wgt_date = wgt_ptf_df.loc[i, "index"]
            wgt = wgt_ptf_df.loc[i, cols_name_wgt]
            ptf_ret = []
            for j in range(returns_df.shape[0]):
                if returns_df.loc[j, "index"] <= wgt_date:
                    ptf_ret.append(
                        np.dot(
                            np.array(wgt), np.array(returns_df.loc[j, cols_name_ret])
                        )
                    )
                else:
                    break
            hist_volatility_ptf.loc[i, "hist_vola"] = np.std(ptf_ret) * np.sqrt(
                freq_dict[frequency]
            )

        print("#--: Finish to compute ptf historic volatility")

        return hist_volatility_ptf

    def compute_series_volatility(
        self,
        df: pd.DataFrame,
        field_returns: str,
        frequency=["daily", "weekly", "monthly"],
    ):
        """Function for computing yearly volatility of a series.

        Given a series computing yearly volatility, knowing the frequency observation.
        """
        return np.std(df[field_returns]) * np.sqrt(freq_dict[frequency])

    def fit_norm_distribution(self, df: pd.DataFrame, col_return: str):
        """Function for fitting normal distribution on returns.

        Args:
            - df: pandas dataframe with returns
            - col_return: name of returns column
        """
        # Get returns
        data = df[col_return]

        # Get histogram of original data
        # y_hist, x = np.histogram(data, bins=int(round(data.shape[0]*0.1,0)), density=True)
        # x_hist = (x + np.roll(x, -1))[:-1] / 2.0
        ax = plt.hist(data, bins=int(round(data.shape[0] * 0.2, 0)), density=True)
        x_hist = ax[1]
        y_hist = ax[0]
        # Get attribute distribution
        distribution = st.norm
        # Set params distribution - fit dist to data
        params = distribution.fit(data)
        # Separate parts of parameters
        arg = params[:-2]
        loc = params[-2]
        scale = params[-1]
        # Get same start and end points of distribution
        start = (
            distribution.ppf(0.01, *arg, loc=loc, scale=scale)
            if arg
            else distribution.ppf(0.01, loc=loc, scale=scale)
        )
        end = (
            distribution.ppf(0.99, *arg, loc=loc, scale=scale)
            if arg
            else distribution.ppf(0.99, loc=loc, scale=scale)
        )
        # Build PDF and turn into pandas Series
        x_line = np.linspace(start, end, data.shape[0])
        y_line = distribution.pdf(x_line, loc=loc, scale=scale, *arg)

        return x_hist, y_hist, x_line, y_line


class TrackingErrorVolatility:
    def __init__(self, series_1, series_2, days):
        """
        Classes for computing tracking error volatility between two series

        INPUT:
        - series_1 = series with date as index and last price as value
        - series_2 = series with date as index and last price as value
        - day = days window for computing tracking error volatility
        """
        self.series_1 = series_1
        self.series_2 = series_2
        self.days = days

    def compute_tracking_error(self):
        """
        Function for computing tracking error volatility

        """
        # Convert series in dataframe
        pd_df_1 = pd.DataFrame(self.series_1)
        pd_df_2 = pd.DataFrame(self.series_2)

        # Join the series for align price
        couple_series = pd_df_1.merge(pd_df_2, on="Date")

        # Check if there are enough days
        if couple_series.shape[0] < self.days:
            raise Exception(
                "There aren't enough days for computing Tracking Error Volatility"
            )

        # Compute returns
        couple_series["return_1"] = (
            couple_series["Close_x"] / couple_series["Close_x"].shift(1) - 1
        )
        couple_series["return_2"] = (
            couple_series["Close_y"] / couple_series["Close_y"].shift(1) - 1
        )

        # Compute delta returns
        couple_series["delta_ret"] = (
            couple_series["return_2"] - couple_series["return_1"]
        )

        # Compute standard deviation
        std_delta_ret = np.std(couple_series.delta_ret)

        return std_delta_ret
