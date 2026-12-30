import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from market_valuation.stats.statistical_analysis import Stats


def test_fit_norm_distribution():
    """The fitted density peaks at the sample mean with height 1/(std*sqrt(2pi))."""
    rng_obj = np.random.default_rng(1234)
    returns_df = pd.DataFrame({"returns": rng_obj.normal(0.01, 0.02, 1000)})
    _, y_hist, x_line, y_line = Stats().fit_norm_distribution(returns_df, "returns")
    plt.close("all")
    mean, std = returns_df.returns.mean(), returns_df.returns.std(ddof=0)
    assert x_line[np.argmax(y_line)] == pytest.approx(mean, abs=1e-3)
    assert y_line.max() == pytest.approx(1 / (std * np.sqrt(2 * np.pi)), rel=1e-3)
    assert len(y_hist) == 200
