# Portfolio Optimization Engine

![tests](https://github.com/ming3465/Portofolio-Optimization-Engine/actions/workflows/tests.yml/badge.svg)

> Built a Python portfolio optimization engine comparing Markowitz mean-variance and CVaR tail-risk models, validated with walk-forward backtesting and Monte Carlo stress testing.

The engine takes real daily prices for a basket of ETFs, builds portfolios with
two different optimization methods, and tests them honestly: every decision in
the backtest only uses data that was available at the time.

![Equity curve](docs/images/equity_curve.png)

## Results (2011 to Dec 2026, 10 ETFs, monthly rebalancing, 10 bps costs)

| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown | Daily CVaR 95% | Turnover / Rebalance |
|---|---|---|---|---|---|---|
| Equal Weight (baseline) | 7.7% | 11.0% | 0.73 | -25.8% | 1.6% | 1.3% |
| Markowitz | 6.9% | 12.3% | 0.60 | -26.1% | 1.9% | 22.1% |
| **CVaR** | 6.2% | **7.8%** | **0.81** | **-23.7%** | **1.2%** | 17.7% |

**What this says, in plain words**

* **CVaR gave the best risk-adjusted result.** It had the highest Sharpe ratio,
  about 30% less volatility than equal weight, the smallest drawdown and the
  smallest tail losses. The price: a lower total return.
* **Markowitz did worse than the simple 1/N baseline.** It relies on estimates of
  expected returns, which are very noisy, so it chases last year's winners. This
  is a well-known weakness, and the backtest shows it clearly.
* **Optimizers trade more.** Markowitz and CVaR turn over about 20% of the
  portfolio each month versus about 1% for equal weight, so trading costs matter.

In the Monte Carlo stress test (10,000 simulated next months), today's CVaR
portfolio has an expected worst-5% loss of about 4% versus about 8% for
Markowitz, and the gap stays when volatility is doubled. Full numbers and charts
are in [docs/results.md](docs/results.md). Regenerate them with the latest data
at any time (see below), so the numbers will move a little.

## How it works

```
 Yahoo Finance ──> data.py ──> daily returns
                   (cached)         │
                                    ├──> optimizers.py: Markowitz (mean vs variance)
                                    │
                                    ├──> monte_carlo.py: 1,000s of future scenarios
                                    │          │
                                    │          └──> optimizers.py: CVaR (worst 5% of scenarios)
                                    │
                                    └──> backtest.py: walk-forward test ──> metrics.py
                                                                             │
                                               app.py (Streamlit dashboard) <┘
```

**1. Data** ([portopt/data.py](portopt/data.py)). Adjusted daily closes from
Yahoo Finance up to the latest close, saved to `data/cache/` so repeated runs
are instant. The cache refreshes itself after 12 hours.

**2. Markowitz mean-variance** ([portopt/optimizers.py](portopt/optimizers.py)).
Picks the mix with the best balance of expected return against *variance*:

    maximize  μᵀw − (λ/2)·wᵀΣw     subject to  Σw = 1,  0 ≤ w ≤ 40%

The covariance matrix Σ is shrunk toward its diagonal to reduce estimation noise.

**3. Monte Carlo simulation** ([portopt/monte_carlo.py](portopt/monte_carlo.py)).
Builds thousands of possible next months by stitching together random 5-day
blocks of real history (a *block bootstrap*). This keeps crashes, fat tails and
cross-asset correlation as they really were. Normal and Student-t generators are
also included, plus a volatility multiplier for stress tests.

**4. CVaR optimization** ([portopt/optimizers.py](portopt/optimizers.py)).
CVaR at 95% is the *average loss in the worst 5% of scenarios*. Unlike variance,
it only cares about the downside. Using the Monte Carlo scenarios, it is solved
as a linear program (Rockafellar & Uryasev, 2000):

    maximize  mean(scenario returns)ᵀw − λ·CVaR₉₅(w)

Both optimizers are convex problems solved with [CVXPY](https://www.cvxpy.org/)
(Clarabel solver), so the solution is the true optimum for the given inputs.

**5. Walk-forward backtest** ([portopt/backtest.py](portopt/backtest.py)).
Every 21 trading days: take the last 252 days, choose weights, hold them while
they drift with prices, pay 10 bps on everything traded, repeat. A unit test
changes the future data and checks that no earlier decision changes, which
proves there is no look-ahead bias.

**6. Metrics** ([portopt/metrics.py](portopt/metrics.py)). Annual return,
volatility, Sharpe ratio, max drawdown, Calmar ratio, historical CVaR and
turnover, compared against the equal-weight baseline.

## Dashboard

```bash
streamlit run app.py
```

* **Today's portfolios**: the weights each method would hold right now.
* **Walk-forward backtest**: metrics table, growth of $1, drawdowns, weights over time.
* **Monte Carlo stress test**: VaR and CVaR for any horizon, a volatility
  multiplier to simulate turbulent markets, and a fan chart of possible outcomes.
* **How it works**: the ideas above in plain English.

Every setting (tickers, dates, risk aversion, CVaR confidence, lookback,
rebalance frequency, costs, number of scenarios) can be changed from the sidebar.

## Quick start

```bash
git clone https://github.com/ming3465/Portofolio-Optimization-Engine.git
cd Portofolio-Optimization-Engine
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

pytest                          # 30 tests, run offline on synthetic data
python scripts/run_backtest.py  # downloads data, writes docs/results.md and charts
streamlit run app.py            # interactive dashboard
```

## Project structure

```
portopt/
  data.py          download + cache prices (yfinance)
  optimizers.py    equal weight, Markowitz, CVaR (CVXPY)
  monte_carlo.py   scenario simulation, VaR/CVaR summary
  backtest.py      walk-forward engine with costs and turnover
  metrics.py       Sharpe, drawdown, CVaR, ...
app.py             Streamlit dashboard
scripts/
  run_backtest.py  command-line pipeline, writes docs/results.md
tests/             pytest suite (no network needed)
docs/              generated report and charts
```

## Limitations

* Past performance is not a forecast. Results depend on the chosen ETFs, period
  and settings.
* Expected returns are estimated from one year of history, which is noisy (this is
  the main reason Markowitz struggles here).
* Bootstrapped scenarios can only replay the kinds of days that already happened.
* No taxes, slippage beyond a flat cost, or short selling.

This is a research and learning project. It does not place trades and is not
investment advice.
