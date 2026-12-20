import numpy as np
import pytest

from portopt import monte_carlo as mc


@pytest.mark.parametrize("method", mc.METHODS)
def test_shapes(synthetic_returns, method):
    sims = mc.simulate_daily_returns(synthetic_returns, n_sims=300, horizon=21, method=method, seed=1)
    assert sims.shape == (300, 21, synthetic_returns.shape[1])
    assert mc.horizon_returns(sims).shape == (300, synthetic_returns.shape[1])


def test_bootstrap_only_uses_real_days(synthetic_returns):
    sims = mc.simulate_daily_returns(synthetic_returns, n_sims=50, horizon=10, seed=2)
    real_rows = {tuple(row) for row in synthetic_returns.to_numpy()}
    assert all(tuple(day) in real_rows for day in sims.reshape(-1, sims.shape[-1]))


def test_seed_makes_results_reproducible(synthetic_returns):
    a = mc.simulate_daily_returns(synthetic_returns, n_sims=20, seed=7)
    b = mc.simulate_daily_returns(synthetic_returns, n_sims=20, seed=7)
    np.testing.assert_array_equal(a, b)


def test_normal_matches_historical_covariance(synthetic_returns):
    sims = mc.simulate_daily_returns(synthetic_returns, n_sims=4000, horizon=5, method="normal", seed=3)
    sim_cov = np.cov(sims.reshape(-1, sims.shape[-1]), rowvar=False)
    hist_cov = synthetic_returns.cov().to_numpy()
    np.testing.assert_allclose(sim_cov, hist_cov, rtol=0.1, atol=1e-6)


def test_vol_scale_increases_spread(synthetic_returns):
    base = mc.simulate_daily_returns(synthetic_returns, n_sims=500, seed=4)
    stressed = mc.simulate_daily_returns(synthetic_returns, n_sims=500, seed=4, vol_scale=2.0)
    assert stressed.std() > 1.8 * base.std()


def test_portfolio_paths_and_risk_summary():
    # One asset that returns +1% every day for 2 days, in every scenario.
    sims = np.full((10, 2, 1), 0.01)
    paths = mc.portfolio_paths([1.0], sims)
    np.testing.assert_allclose(paths[:, -1], 1.01**2)

    summary = mc.risk_summary(np.linspace(-0.10, 0.09, 20), beta=0.9)
    assert summary["cvar"] >= summary["var"]  # average tail loss >= tail threshold
    assert summary["prob_loss"] == pytest.approx(0.5)
