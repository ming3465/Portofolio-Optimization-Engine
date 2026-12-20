import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    """Two years of fake daily returns for 4 assets with different risk levels.

    "SAFE" is low volatility, "RISKY" is high volatility with fat tails, so the
    optimizers have a clear choice to make. Deterministic (fixed seed).
    """
    rng = np.random.default_rng(0)
    n_days = 600
    vols = np.array([0.003, 0.008, 0.012, 0.020])
    means = np.array([0.0002, 0.0004, 0.0005, 0.0006])
    corr = np.array(
        [
            [1.0, 0.2, 0.1, 0.0],
            [0.2, 1.0, 0.5, 0.4],
            [0.1, 0.5, 1.0, 0.6],
            [0.0, 0.4, 0.6, 1.0],
        ]
    )
    cov = np.outer(vols, vols) * corr
    # Student-t draws give fat tails, which is where CVaR differs from variance.
    z = rng.multivariate_normal(np.zeros(4), cov, size=n_days)
    g = rng.chisquare(4, size=(n_days, 1)) / 4
    data = means + z / np.sqrt(g) * np.sqrt(0.5)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(data, index=idx, columns=["SAFE", "MID", "GROWTH", "RISKY"])
