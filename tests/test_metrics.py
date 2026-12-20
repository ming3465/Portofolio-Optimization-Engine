import numpy as np
import pandas as pd
import pytest

from portopt import metrics


def test_max_drawdown_known_example():
    # 100 -> 120 -> 60 -> 90: worst fall is 120 -> 60 = -50%.
    r = pd.Series([0.20, -0.50, 0.50])
    assert metrics.max_drawdown(r) == pytest.approx(-0.50)


def test_annualized_return_of_constant_growth():
    daily = (1.10) ** (1 / 252) - 1  # exactly +10% per year
    r = pd.Series(np.full(504, daily))
    assert metrics.annualized_return(r) == pytest.approx(0.10)


def test_sharpe_sign_and_scale():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 5000))
    assert metrics.sharpe_ratio(r) == pytest.approx(0.1 * np.sqrt(252), rel=0.25)
    assert metrics.sharpe_ratio(-r) < 0


def test_historical_cvar_is_average_of_worst_days():
    r = pd.Series(np.arange(-10, 10) / 100)  # -10% ... +9%
    # worst 10% of 20 days = the 2 worst days: -10% and -9%
    assert metrics.historical_cvar(r, beta=0.90) == pytest.approx(0.095)


def test_summarize_has_one_row_per_strategy():
    rets = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.0, 0.01, -0.01]})
    turnover = pd.DataFrame({"A": [0.1, 0.2], "B": [0.0, 0.0]})
    table = metrics.summarize(rets, turnover)
    assert list(table.index) == ["A", "B"]
    assert table.loc["A", "Avg Turnover / Rebalance"] == pytest.approx(0.15)
