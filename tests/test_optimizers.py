import numpy as np
import pytest

from portopt import monte_carlo as mc
from portopt import optimizers as opt


def _check_valid(w, max_weight):
    assert w.sum() == pytest.approx(1.0, abs=1e-8)
    assert (w >= 0).all()
    assert (w <= max_weight + 1e-6).all()


def test_equal_weights():
    w = opt.equal_weights(["A", "B", "C", "D"])
    np.testing.assert_allclose(w.to_numpy(), 0.25)


def test_markowitz_respects_constraints(synthetic_returns):
    w = opt.markowitz_weights(synthetic_returns, max_weight=0.5)
    _check_valid(w, 0.5)
    assert list(w.index) == list(synthetic_returns.columns)


def test_higher_risk_aversion_lowers_volatility(synthetic_returns):
    _, sigma = opt.estimate_moments(synthetic_returns)
    vol = lambda w: float(np.sqrt(w @ sigma @ w))
    aggressive = opt.markowitz_weights(synthetic_returns, risk_aversion=1.0, max_weight=1.0)
    defensive = opt.markowitz_weights(synthetic_returns, risk_aversion=50.0, max_weight=1.0)
    assert vol(defensive.to_numpy()) < vol(aggressive.to_numpy())


def test_cap_below_one_over_n_is_relaxed(synthetic_returns):
    # 4 assets with a 10% cap is impossible; the cap is raised to 25%.
    w = opt.markowitz_weights(synthetic_returns, max_weight=0.10)
    np.testing.assert_allclose(w.to_numpy(), 0.25, atol=1e-6)


# --- CVaR ------------------------------------------------------------------

def _scenarios(returns, seed=0):
    return mc.horizon_returns(mc.simulate_daily_returns(returns, n_sims=1500, horizon=21, seed=seed))


def test_cvar_respects_constraints(synthetic_returns):
    w = opt.cvar_weights(_scenarios(synthetic_returns), synthetic_returns.columns, max_weight=0.6)
    _check_valid(w, 0.6)


def test_cvar_beats_other_portfolios_on_its_own_scenarios(synthetic_returns):
    scen = _scenarios(synthetic_returns)
    cols = synthetic_returns.columns
    # risk_aversion large => essentially "minimize CVaR".
    w_cvar = opt.cvar_weights(scen, cols, risk_aversion=100.0, max_weight=1.0)
    w_eq = opt.equal_weights(cols)
    w_mv = opt.markowitz_weights(synthetic_returns, max_weight=1.0)
    best = opt.portfolio_cvar(scen, w_cvar)
    assert best <= opt.portfolio_cvar(scen, w_eq) + 1e-9
    assert best <= opt.portfolio_cvar(scen, w_mv) + 1e-9


def test_cvar_avoids_fat_tailed_asset(synthetic_returns):
    scen = _scenarios(synthetic_returns)
    w = opt.cvar_weights(scen, synthetic_returns.columns, risk_aversion=100.0, max_weight=1.0)
    assert w["RISKY"] < 0.05
    assert w["SAFE"] > 0.5
