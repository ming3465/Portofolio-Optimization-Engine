# Portfolio Optimization Engine

![tests](https://github.com/ming3465/Portofolio-Optimization-Engine/actions/workflows/tests.yml/badge.svg)

> Built a Python portfolio optimization engine comparing Markowitz mean-variance and CVaR tail-risk models, validated with walk-forward backtesting and Monte Carlo stress testing.

![Equity curve](docs/images/equity_curve.png)

## Features

- **Data**: daily prices from Yahoo Finance, cached locally
- **Markowitz**: balances expected return against volatility
- **CVaR**: minimizes the average loss in the worst 5% of scenarios
- **Monte Carlo**: simulates thousands of future scenarios to feed CVaR and stress-test portfolios
- **Walk-forward backtest**: monthly rebalancing with trading costs, compared to an equal-weight baseline
- **Streamlit dashboard** to explore everything interactively

## Results (2011–2026, 10 ETFs)

| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Equal Weight | 7.7% | 11.0% | 0.73 | -25.8% |
| Markowitz | 6.9% | 12.3% | 0.60 | -26.1% |
| **CVaR** | 6.2% | **7.8%** | **0.81** | **-23.7%** |

CVaR gave the best risk-adjusted return with the smallest drawdowns. Full results are in [docs/results.md](docs/results.md).

## Quick start

```bash
pip install -r requirements.txt
pytest                          # run tests
python scripts/run_backtest.py  # regenerate results
streamlit run app.py            # launch dashboard
```

## Tech stack

Python · CVXPY · pandas · NumPy · yfinance · Streamlit · Plotly · pytest
