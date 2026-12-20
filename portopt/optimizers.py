"""Portfolio optimizers, written as convex problems with CVXPY.

Every optimizer returns long-only weights that add up to 1, with an optional
cap on any single asset (``max_weight``) so the result stays diversified.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _base_constraints(w: cp.Variable, max_weight: float) -> list:
    """Fully invested, no short selling, no asset above ``max_weight``."""
    return [cp.sum(w) == 1, w >= 0, w <= max_weight]


def _feasible_cap(max_weight: float, n_assets: int) -> float:
    # With n assets the cap must be at least 1/n, otherwise weights cannot sum to 1.
    return max(float(max_weight), 1.0 / n_assets)


def _solve(problem: cp.Problem) -> None:
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            problem.solve(solver=solver)
        except cp.SolverError:
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return
    raise RuntimeError(f"Optimization failed (status: {problem.status}).")


def _clean(weights: np.ndarray, index) -> pd.Series:
    """Remove solver noise: clip tiny negatives and renormalize to sum to 1."""
    w = np.clip(np.asarray(weights, dtype=float).ravel(), 0.0, None)
    w[w < 1e-6] = 0.0
    return pd.Series(w / w.sum(), index=index, name="weight")


def equal_weights(columns) -> pd.Series:
    """The simple baseline: 1/N in every asset."""
    n = len(columns)
    return pd.Series(np.full(n, 1.0 / n), index=columns, name="weight")


# ---------------------------------------------------------------------------
# Markowitz mean-variance
# ---------------------------------------------------------------------------

def shrink_covariance(returns: pd.DataFrame, shrinkage: float = 0.1) -> np.ndarray:
    """Sample covariance pulled a little toward its diagonal.

    The raw sample covariance is noisy, and optimizers love to exploit noise.
    Blending it with the diagonal (variances only) makes it more stable.
    """
    sample = returns.cov().to_numpy()
    target = np.diag(np.diag(sample))
    cov = (1.0 - shrinkage) * sample + shrinkage * target
    return (cov + cov.T) / 2.0


def estimate_moments(returns: pd.DataFrame, shrinkage: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Annualized expected returns and covariance matrix from daily returns."""
    mu = returns.mean().to_numpy() * TRADING_DAYS
    sigma = shrink_covariance(returns, shrinkage) * TRADING_DAYS
    return mu, sigma


def markowitz_weights(
    returns: pd.DataFrame,
    risk_aversion: float = 10.0,
    max_weight: float = 0.4,
    shrinkage: float = 0.1,
) -> pd.Series:
    """Classic mean-variance portfolio.

    maximize    mu' w  -  (risk_aversion / 2) * w' Sigma w
    subject to  sum(w) = 1,  0 <= w <= max_weight

    In words: earn as much expected return as possible, but pay a penalty for
    variance. A higher ``risk_aversion`` means a safer, lower-volatility mix.
    """
    mu, sigma = estimate_moments(returns, shrinkage)
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(sigma))
    objective = cp.Maximize(mu @ w - 0.5 * risk_aversion * risk)
    problem = cp.Problem(objective, _base_constraints(w, _feasible_cap(max_weight, n)))
    _solve(problem)
    return _clean(w.value, returns.columns)


# ---------------------------------------------------------------------------
# CVaR (tail risk)
# ---------------------------------------------------------------------------

def cvar_weights(
    scenarios: np.ndarray,
    columns,
    beta: float = 0.95,
    risk_aversion: float = 1.0,
    max_weight: float = 0.4,
) -> pd.Series:
    """Portfolio that protects against the worst outcomes.

    ``scenarios`` is an (n_scenarios, n_assets) array of possible future
    returns, for example from :mod:`portopt.monte_carlo`.

    CVaR at level beta = the average loss in the worst (1 - beta) share of
    scenarios. With beta = 0.95 that is "the average of the worst 5%".

    Variance treats upside and downside the same; CVaR only looks at the bad
    tail, which is what investors actually worry about.

    It is solved as a linear program (Rockafellar & Uryasev, 2000):

    maximize    mean' w  -  risk_aversion * CVaR
    where       CVaR = alpha + 1 / ((1 - beta) * S) * sum(u_s)
    subject to  u_s >= loss_s - alpha,  u_s >= 0     (u_s: loss beyond alpha)
                loss_s = -scenario_s' w
                sum(w) = 1,  0 <= w <= max_weight

    At the optimum, ``alpha`` equals the VaR (the cut-off for the worst tail).
    """
    scenarios = np.asarray(scenarios, dtype=float)
    n_scen, n = scenarios.shape
    w = cp.Variable(n)
    alpha = cp.Variable()
    excess = cp.Variable(n_scen, nonneg=True)

    losses = -scenarios @ w
    cvar = alpha + cp.sum(excess) / ((1.0 - beta) * n_scen)
    expected = scenarios.mean(axis=0) @ w

    constraints = _base_constraints(w, _feasible_cap(max_weight, n)) + [excess >= losses - alpha]
    problem = cp.Problem(cp.Maximize(expected - risk_aversion * cvar), constraints)
    _solve(problem)
    return _clean(w.value, columns)


def portfolio_cvar(scenarios: np.ndarray, weights, beta: float = 0.95) -> float:
    """Empirical CVaR (as a positive loss) of a portfolio over scenarios."""
    port = np.asarray(scenarios, dtype=float) @ np.asarray(weights, dtype=float)
    cutoff = np.quantile(port, 1.0 - beta)
    return float(-port[port <= cutoff].mean())
