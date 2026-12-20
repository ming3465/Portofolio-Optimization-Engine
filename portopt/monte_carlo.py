"""Monte Carlo simulation of future return scenarios.

We generate thousands of possible "next month" paths for all assets at once.
These scenarios are used twice:

1. As the input to the CVaR optimizer (it picks weights that do well in the
   worst scenarios).
2. As a stress test: given some weights, how bad can the next month get?

Three ways to simulate:

* ``bootstrap`` (default): replay random blocks of real historical days.
  Keeps fat tails, crashes and cross-asset correlation exactly as they were.
* ``normal``: draw from a multivariate normal with the historical mean and
  covariance. Smooth, thin tails; a useful contrast.
* ``t``: multivariate Student-t. Same covariance as ``normal`` but fatter tails.

``vol_scale`` stretches every simulated day away from the average day, which
is a simple way to ask "what if markets were 1.5x as volatile?"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ("bootstrap", "normal", "t")


def simulate_daily_returns(
    returns: pd.DataFrame,
    n_sims: int = 2000,
    horizon: int = 21,
    method: str = "bootstrap",
    block_size: int = 5,
    t_dof: float = 5.0,
    vol_scale: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate daily returns. Output shape: (n_sims, horizon, n_assets)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = np.random.default_rng(seed)
    hist = returns.to_numpy(dtype=float)
    n_days, n_assets = hist.shape
    mu = hist.mean(axis=0)

    if method == "bootstrap":
        block_size = max(1, min(block_size, n_days))
        n_blocks = -(-horizon // block_size)  # ceiling division
        starts = rng.integers(0, n_days - block_size + 1, size=(n_sims, n_blocks))
        idx = (starts[:, :, None] + np.arange(block_size)).reshape(n_sims, -1)[:, :horizon]
        sims = hist[idx]
    else:
        cov = np.cov(hist, rowvar=False)
        z = rng.multivariate_normal(np.zeros(n_assets), cov, size=(n_sims, horizon))
        if method == "t":
            # Scale normal draws by a chi-square factor; rescale so the
            # covariance matches the historical one.
            g = rng.chisquare(t_dof, size=(n_sims, horizon, 1)) / t_dof
            z = z / np.sqrt(g) * np.sqrt((t_dof - 2.0) / t_dof)
        sims = mu + z

    if vol_scale != 1.0:
        sims = mu + vol_scale * (sims - mu)
    # A simple return can never be below -100%.
    return np.maximum(sims, -0.99)


def horizon_returns(daily_sims: np.ndarray) -> np.ndarray:
    """Compound each simulated path into one total return per asset.

    (n_sims, horizon, n_assets) -> (n_sims, n_assets)
    """
    return np.prod(1.0 + daily_sims, axis=1) - 1.0


def portfolio_paths(weights, daily_sims: np.ndarray, start_value: float = 1.0) -> np.ndarray:
    """Value of the portfolio along every simulated path.

    Assumes the weights are kept constant (rebalanced daily) over the horizon.
    Output shape: (n_sims, horizon + 1), first column is ``start_value``.
    """
    w = np.asarray(weights, dtype=float)
    daily = daily_sims @ w  # (n_sims, horizon)
    growth = np.cumprod(1.0 + daily, axis=1)
    start = np.ones((daily.shape[0], 1))
    return start_value * np.hstack([start, growth])


def risk_summary(final_returns: np.ndarray, beta: float = 0.95) -> dict:
    """Plain-English risk numbers for a set of simulated portfolio returns.

    VaR  (Value at Risk): the loss you exceed only (1 - beta) of the time.
    CVaR (Conditional VaR, a.k.a. Expected Shortfall): the average loss in
         those worst (1 - beta) cases. CVaR is what the CVaR optimizer minimizes.
    """
    r = np.asarray(final_returns, dtype=float).ravel()
    var_threshold = np.quantile(r, 1.0 - beta)
    tail = r[r <= var_threshold]
    return {
        "expected_return": float(r.mean()),
        "median_return": float(np.median(r)),
        "volatility": float(r.std()),
        "var": float(-var_threshold),
        "cvar": float(-tail.mean()),
        "prob_loss": float((r < 0).mean()),
        "worst_case": float(r.min()),
        "best_case": float(r.max()),
    }
