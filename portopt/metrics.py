"""Performance statistics for daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def wealth_curve(returns: pd.Series, start_value: float = 1.0) -> pd.Series:
    """Growth of ``start_value`` invested at the start."""
    return start_value * (1.0 + returns).cumprod()


def annualized_return(returns: pd.Series) -> float:
    """Compound annual growth rate (CAGR)."""
    total = float((1.0 + returns).prod())
    return total ** (TRADING_DAYS / len(returns)) - 1.0


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Average excess return per unit of volatility, annualized.

    ``risk_free`` is an annual rate, e.g. 0.04 for 4%.
    """
    excess = returns - risk_free / TRADING_DAYS
    vol = excess.std()
    if vol == 0:
        return float("nan")
    return float(excess.mean() / vol * np.sqrt(TRADING_DAYS))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """How far below its previous peak the portfolio is on each day (<= 0)."""
    wealth = wealth_curve(returns)
    return wealth / wealth.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough fall, e.g. -0.25 means a 25% drop."""
    return float(drawdown_series(returns).min())


def historical_cvar(returns: pd.Series, beta: float = 0.95) -> float:
    """Average daily loss on the worst (1 - beta) share of days (positive number)."""
    cutoff = returns.quantile(1.0 - beta)
    return float(-returns[returns <= cutoff].mean())


def summarize(
    returns: pd.DataFrame,
    turnover: pd.DataFrame | None = None,
    risk_free: float = 0.0,
) -> pd.DataFrame:
    """One row per strategy with the headline numbers."""
    rows = {}
    for name in returns.columns:
        r = returns[name].dropna()
        ann_ret = annualized_return(r)
        mdd = max_drawdown(r)
        row = {
            "Annual Return": ann_ret,
            "Annual Volatility": annualized_volatility(r),
            "Sharpe Ratio": sharpe_ratio(r, risk_free),
            "Max Drawdown": mdd,
            "Calmar Ratio": ann_ret / abs(mdd) if mdd < 0 else float("nan"),
            "Daily CVaR 95%": historical_cvar(r, 0.95),
            "Final Value of $1": float(wealth_curve(r).iloc[-1]),
        }
        if turnover is not None and name in turnover:
            row["Avg Turnover / Rebalance"] = float(turnover[name].mean())
        rows[name] = row
    return pd.DataFrame(rows).T
