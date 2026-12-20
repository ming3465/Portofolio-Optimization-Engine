"""Walk-forward backtest.

The idea in one sentence: at each rebalance date, look only at the past
(``lookback`` days), choose weights, then hold them until the next rebalance
and record what actually happened. Repeat until today.

Because every decision uses only data available at that time, there is no
look-ahead bias: the result is an honest estimate of how the strategy would
have done.

Details that make it realistic:

* Between rebalances the weights drift with prices (we do not magically stay
  at the target).
* Trading costs are charged on every rebalance (``cost_bps`` per unit traded).
* Turnover is recorded: how much of the portfolio was traded each time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import metrics
from . import monte_carlo as mc
from . import optimizers as opt

EQUAL = "Equal Weight"
MARKOWITZ = "Markowitz"
CVAR = "CVaR"
STRATEGIES = (EQUAL, MARKOWITZ, CVAR)


@dataclass
class BacktestConfig:
    lookback: int = 252           # days of history used for each decision (~1 year)
    rebalance_every: int = 21     # trading days between rebalances (~monthly)
    max_weight: float = 0.40      # cap per asset
    cost_bps: float = 10.0        # trading cost: 10 bps = 0.10% of the amount traded
    # Markowitz
    risk_aversion: float = 10.0
    shrinkage: float = 0.10
    # CVaR + Monte Carlo
    cvar_beta: float = 0.95
    cvar_risk_aversion: float = 1.0
    n_sims: int = 1000
    horizon: int = 21
    mc_method: str = "bootstrap"
    seed: int = 42


@dataclass
class BacktestResult:
    returns: pd.DataFrame                 # daily net returns, one column per strategy
    weights: dict[str, pd.DataFrame]      # target weights chosen at each rebalance
    turnover: pd.DataFrame                # one-way turnover at each rebalance
    config: BacktestConfig = field(default_factory=BacktestConfig)

    def metrics(self, risk_free: float = 0.0) -> pd.DataFrame:
        # The first rebalance is the initial purchase, not real turnover.
        return metrics.summarize(self.returns, self.turnover.iloc[1:], risk_free)

    def wealth(self) -> pd.DataFrame:
        return (1.0 + self.returns).cumprod()


def target_weights(
    window: pd.DataFrame,
    cfg: BacktestConfig,
    strategies=STRATEGIES,
    seed: int | None = None,
) -> dict[str, pd.Series]:
    """Weights each strategy would choose given only ``window`` of history."""
    out = {}
    if EQUAL in strategies:
        out[EQUAL] = opt.equal_weights(window.columns)
    if MARKOWITZ in strategies:
        out[MARKOWITZ] = opt.markowitz_weights(
            window, cfg.risk_aversion, cfg.max_weight, cfg.shrinkage
        )
    if CVAR in strategies:
        sims = mc.simulate_daily_returns(
            window, n_sims=cfg.n_sims, horizon=cfg.horizon, method=cfg.mc_method,
            seed=cfg.seed if seed is None else seed,
        )
        out[CVAR] = opt.cvar_weights(
            mc.horizon_returns(sims), window.columns,
            beta=cfg.cvar_beta, risk_aversion=cfg.cvar_risk_aversion, max_weight=cfg.max_weight,
        )
    return out


def run_backtest(
    returns: pd.DataFrame,
    cfg: BacktestConfig | None = None,
    strategies=STRATEGIES,
    progress: Callable[[float], None] | None = None,
) -> BacktestResult:
    """Run the walk-forward backtest on daily ``returns`` (rows = dates)."""
    cfg = cfg or BacktestConfig()
    R = returns.to_numpy(dtype=float)
    dates = returns.index
    n_days, n_assets = R.shape
    if n_days <= cfg.lookback + 1:
        raise ValueError(
            f"Need more than {cfg.lookback} days of returns, got {n_days}. "
            "Use an earlier start date or a shorter lookback."
        )

    rebalance_days = list(range(cfg.lookback, n_days, cfg.rebalance_every))
    cost_rate = cfg.cost_bps / 10_000.0

    daily = {s: np.empty(n_days - cfg.lookback) for s in strategies}
    holdings = {s: np.zeros(n_assets) for s in strategies}  # start in cash
    weight_log = {s: [] for s in strategies}
    turnover_log = {s: [] for s in strategies}

    for k, t in enumerate(rebalance_days):
        window = returns.iloc[t - cfg.lookback : t]  # strictly before day t
        targets = target_weights(window, cfg, strategies, seed=cfg.seed + k)
        end = min(t + cfg.rebalance_every, n_days)

        for s in strategies:
            w = targets[s].to_numpy()
            traded = np.abs(w - holdings[s]).sum()
            turnover_log[s].append(0.5 * traded)  # one-way turnover
            weight_log[s].append(w)

            for d in range(t, end):
                gross = float(w @ R[d])
                daily[s][d - cfg.lookback] = gross - (traded * cost_rate if d == t else 0.0)
                w = w * (1.0 + R[d]) / (1.0 + gross)  # weights drift with prices
            holdings[s] = w

        if progress is not None:
            progress((k + 1) / len(rebalance_days))

    reb_dates = dates[rebalance_days]
    return BacktestResult(
        returns=pd.DataFrame(daily, index=dates[cfg.lookback :]),
        weights={
            s: pd.DataFrame(weight_log[s], index=reb_dates, columns=returns.columns)
            for s in strategies
        },
        turnover=pd.DataFrame(turnover_log, index=reb_dates),
        config=cfg,
    )
