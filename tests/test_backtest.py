import numpy as np
import pandas as pd
import pytest

from portopt import backtest as bt

FAST = bt.BacktestConfig(lookback=120, rebalance_every=40, n_sims=300, max_weight=0.6)


def test_runs_and_has_expected_shape(synthetic_returns):
    res = bt.run_backtest(synthetic_returns, FAST)
    assert list(res.returns.columns) == list(bt.STRATEGIES)
    assert len(res.returns) == len(synthetic_returns) - FAST.lookback
    assert res.returns.index[0] == synthetic_returns.index[FAST.lookback]
    assert not res.returns.isna().any().any()
    for w in res.weights.values():
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-8)


def test_no_lookahead(synthetic_returns):
    """Changing the future must not change any earlier decision."""
    res_a = bt.run_backtest(synthetic_returns, FAST)
    tampered = synthetic_returns.copy()
    tampered.iloc[-50:] *= -5  # wreck the last 50 days
    res_b = bt.run_backtest(tampered, FAST)

    cutoff = synthetic_returns.index[-50]
    for s in bt.STRATEGIES:
        before = res_a.weights[s].index < cutoff
        pd.testing.assert_frame_equal(res_a.weights[s][before], res_b.weights[s][before])
    pd.testing.assert_frame_equal(res_a.returns.loc[: cutoff - pd.Timedelta(days=1)],
                                  res_b.returns.loc[: cutoff - pd.Timedelta(days=1)])


def test_equal_weight_without_costs_matches_manual_calculation(synthetic_returns):
    cfg = bt.BacktestConfig(lookback=100, rebalance_every=10_000, cost_bps=0.0)
    res = bt.run_backtest(synthetic_returns, cfg, strategies=(bt.EQUAL,))
    # One purchase, then buy-and-hold: final value = average growth of each asset.
    growth = (1 + synthetic_returns.iloc[100:]).prod().mean()
    assert res.wealth()[bt.EQUAL].iloc[-1] == pytest.approx(growth)


def test_costs_reduce_returns(synthetic_returns):
    free = bt.run_backtest(synthetic_returns, bt.BacktestConfig(**{**FAST.__dict__, "cost_bps": 0.0}))
    costly = bt.run_backtest(synthetic_returns, bt.BacktestConfig(**{**FAST.__dict__, "cost_bps": 50.0}))
    assert (costly.wealth().iloc[-1] < free.wealth().iloc[-1]).all()


def test_metrics_table(synthetic_returns):
    table = bt.run_backtest(synthetic_returns, FAST).metrics()
    assert {"Sharpe Ratio", "Max Drawdown", "Avg Turnover / Rebalance"} <= set(table.columns)


def test_too_little_data_raises(synthetic_returns):
    with pytest.raises(ValueError):
        bt.run_backtest(synthetic_returns.iloc[:50], FAST)
