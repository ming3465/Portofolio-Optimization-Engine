"""Run the full pipeline from the command line and save a results report.

    python scripts/run_backtest.py                  # default ETF universe
    python scripts/run_backtest.py --tickers SPY TLT GLD --start 2012-01-01

Writes:
    docs/results.md                 metrics table + Monte Carlo stress test
    docs/images/equity_curve.png    growth of $1 for each strategy
    docs/images/drawdown.png        drawdowns over time
    docs/images/monte_carlo.png     simulated 1-month returns for today's weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portopt import backtest as bt  # noqa: E402
from portopt import metrics  # noqa: E402
from portopt import monte_carlo as mc  # noqa: E402
from portopt.data import DEFAULT_START, DEFAULT_TICKERS, load_prices, to_returns  # noqa: E402

COLORS = {bt.EQUAL: "#8c8c8c", bt.MARKOWITZ: "#1f77b4", bt.CVAR: "#d62728"}


def fmt_table(table: pd.DataFrame) -> str:
    pct = {"Annual Return", "Annual Volatility", "Max Drawdown", "Daily CVaR 95%", "Avg Turnover / Rebalance"}
    lines = ["| Strategy | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    for name, row in table.iterrows():
        cells = [f"{v:.1%}" if col in pct else f"{v:.2f}" for col, v in row.items()]
        lines.append(f"| **{name}** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--refresh", action="store_true", help="ignore the cache and download again")
    p.add_argument("--out", default=str(ROOT / "docs"))
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    prices = load_prices(args.tickers, start=args.start, force_refresh=args.refresh)
    returns = to_returns(prices)
    cfg = bt.BacktestConfig()
    print(f"Data: {len(returns)} days, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")

    result = bt.run_backtest(returns, cfg)
    table = result.metrics()
    print(table.round(3).to_string())

    # --- charts ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for s, series in result.wealth().items():
        ax.plot(series.index, series, label=s, color=COLORS[s], lw=1.6)
    ax.set_title("Walk-forward backtest: growth of $1 (net of 10 bps trading costs)")
    ax.set_ylabel("Portfolio value ($)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "images" / "equity_curve.png", dpi=130)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for s in result.returns:
        dd = metrics.drawdown_series(result.returns[s])
        ax.plot(dd.index, dd * 100, label=s, color=COLORS[s], lw=1.2)
    ax.set_title("Drawdown (% below previous peak)")
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "images" / "drawdown.png", dpi=130)

    # --- Monte Carlo stress test on today's weights -----------------------
    window = returns.iloc[-cfg.lookback :]
    today = bt.target_weights(window, cfg)
    stress_rows = []
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.linspace(-0.25, 0.20, 80)
    for scenario, scale in [("Normal", 1.0), ("Stressed (2x vol)", 2.0)]:
        sims = mc.simulate_daily_returns(returns, n_sims=10_000, horizon=21, vol_scale=scale, seed=7)
        for s, w in today.items():
            final = mc.portfolio_paths(w.to_numpy(), sims)[:, -1] - 1.0
            stats = mc.risk_summary(final, 0.95)
            stress_rows.append({"Scenario": scenario, "Strategy": s, **stats})
            if scale == 1.0:
                ax.hist(final, bins=bins, alpha=0.45, label=s, color=COLORS[s])
    ax.set_title("Monte Carlo: 10,000 simulated next-month returns for today's portfolios")
    ax.set_xlabel("1-month return")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "images" / "monte_carlo.png", dpi=130)

    stress = pd.DataFrame(stress_rows)
    stress_md = ["| Scenario | Strategy | Expected | VaR 95% | CVaR 95% | P(loss) | Worst |", "|---|---|---|---|---|---|---|"]
    for _, r in stress.iterrows():
        stress_md.append(
            f"| {r.Scenario} | {r.Strategy} | {r.expected_return:.2%} | {r['var']:.2%} | "
            f"{r.cvar:.2%} | {r.prob_loss:.0%} | {r.worst_case:.1%} |"
        )

    weights_md = pd.DataFrame(today).T.map(lambda v: f"{v:.0%}" if v > 0.005 else "–")
    weights_lines = ["| Strategy | " + " | ".join(weights_md.columns) + " |", "|---" * (len(weights_md.columns) + 1) + "|"]
    weights_lines += [f"| {n} | " + " | ".join(row) + " |" for n, row in weights_md.iterrows()]

    report = f"""# Results

Generated by `python scripts/run_backtest.py`.

* Universe: {", ".join(returns.columns)}
* Backtest period: {result.returns.index[0]:%Y-%m-%d} to {result.returns.index[-1]:%Y-%m-%d} (data from Yahoo Finance)
* Rebalance every {cfg.rebalance_every} trading days using the last {cfg.lookback} days only
* Max weight per asset {cfg.max_weight:.0%}, trading cost {cfg.cost_bps:.0f} bps
* CVaR at {cfg.cvar_beta:.0%} on {cfg.n_sims:,} bootstrapped {cfg.horizon}-day scenarios

## Walk-forward backtest

{fmt_table(table)}

![Equity curve](images/equity_curve.png)
![Drawdown](images/drawdown.png)

## Today's portfolios

{chr(10).join(weights_lines)}

## Monte Carlo stress test (next 21 trading days)

10,000 scenarios built by bootstrapping 5-day blocks from the full history
since {returns.index[0]:%Y}, so crashes like March 2020 and the 2022 bond
sell-off are in the mix. "Stressed" doubles the day-to-day swings.

{chr(10).join(stress_md)}

![Monte Carlo](images/monte_carlo.png)
"""
    (out / "results.md").write_text(report, encoding="utf-8")
    print(f"\nReport written to {out / 'results.md'}")


if __name__ == "__main__":
    main()
