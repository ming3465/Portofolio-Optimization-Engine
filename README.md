# Portfolio Optimization Engine

![tests](https://github.com/ming3465/Portofolio-Optimization-Engine/actions/workflows/tests.yml/badge.svg)

## Overview

A Python **Portfolio Optimization Engine** that compares Markowitz mean-variance and CVaR tail-risk optimization, validated with walk-forward backtesting and Monte Carlo stress testing. Results can be explored in an interactive Streamlit dashboard.

---

## Features

1. **Historical Data Fetching** with `yfinance`, cached locally
2. **Markowitz Mean-Variance Optimization** balancing return against volatility
3. **CVaR (Tail-Risk) Optimization** minimizing losses in the worst 5% of scenarios
4. **Monte Carlo Simulation** of future scenarios for CVaR and stress testing
5. **Walk-Forward Backtest** with Sharpe, max drawdown and turnover vs an equal-weight baseline
6. **Streamlit Dashboard** to explore weights, backtests and simulations

---

## Results (2011–2026, 10 ETFs)

| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Equal Weight | 7.7% | 11.0% | 0.73 | -25.8% |
| Markowitz | 6.9% | 12.3% | 0.60 | -26.1% |
| **CVaR** | 6.2% | **7.8%** | **0.81** | **-23.7%** |

![Equity curve](docs/images/equity_curve.png)

Full results: [docs/results.md](docs/results.md)

---

## File Structure

```plaintext
Portofolio-Optimization-Engine/
│
├── app.py                     # Streamlit dashboard
├── README.md                  # Project documentation
├── requirements.txt           # Dependencies
├── pyproject.toml             # Project setup
│
├── portopt/                   # Source code
│   ├── data.py                # Data fetching and caching
│   ├── optimizers.py          # Markowitz and CVaR optimizers
│   ├── monte_carlo.py         # Monte Carlo simulations
│   ├── backtest.py            # Walk-forward backtest
│   └── metrics.py             # Financial metrics
│
├── scripts/
│   └── run_backtest.py        # Generates results and charts
│
├── tests/                     # Unit tests
│
└── docs/                      # Results and charts
```

---

## Setup

```bash
git clone https://github.com/ming3465/Portofolio-Optimization-Engine.git
cd Portofolio-Optimization-Engine
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py              # launch the dashboard
python scripts/run_backtest.py    # regenerate results
pytest                            # run tests
```
