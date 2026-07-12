# 📊 Portfolio Risk Assessment: Value at Risk & Expected Shortfall

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=flat&logo=numpy)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat&logo=pandas)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)](https://github.com/NankiKaur/var_monte_carlo)

A quantitative risk model that estimates **Value at Risk (VaR)** and **Expected Shortfall (CVaR)** for a multi-asset portfolio, implemented three independent ways — **Parametric (Variance-Covariance)**, **Historical Simulation**, and **Monte Carlo Simulation** — so results can be cross-validated against each other rather than trusted in isolation.

---

## Why This Project

Risk managers rarely rely on a single VaR methodology, since each makes different assumptions about the return distribution and each fails in different market conditions. This project implements all three standard approaches side by side on the same portfolio, so the discrepancies between methods are visible and explainable — a more realistic exercise than reporting one VaR number in isolation.

---

## Overview

The model simulates **10,000 market scenarios** across a **$1,000,000 portfolio** of five equities to answer:

> *With 95% and 99% confidence, what is the maximum one-day loss this portfolio could face — and if that threshold is breached, how large is the average loss in the tail?*

Correlation between assets is preserved in the Monte Carlo engine using **Cholesky decomposition** of the covariance matrix, rather than simulating each asset independently — a common shortcut that understates real portfolio risk by ignoring how assets move together during stress periods.

---

## Results

Portfolio: **AAPL** (25%), **XOM** (20%), **JPM** (20%), **NVDA** (20%), **JNJ** (15%)

| Metric | 95% Confidence | 99% Confidence |
|---|---|---|
| Parametric VaR | $26,597.40 | $37,954.95 |
| Historical VaR | $25,986.46 | $44,256.86 |
| Monte Carlo VaR | $26,710.82 | $38,305.60 |
| Expected Shortfall (CVaR) | $33,846.53 | $43,802.04 |

**Key observations:**
- Parametric and Monte Carlo VaR agree closely at both confidence levels, which is expected — the Monte Carlo engine draws from a normal distribution, so it should converge toward the parametric closed-form result as simulation count grows.
- Historical VaR diverges more sharply at 99% confidence ($44,256.86 vs. ~$38,000), indicating the actual historical return distribution has fatter left-tail losses than a normal distribution would predict. This is the kind of gap that matters in practice — it's exactly what parametric-only risk models miss.
- Expected Shortfall exceeds VaR at both thresholds, as it must — CVaR always captures the severity of losses beyond the VaR cutoff, not just the cutoff itself.

---

## Methodology

### 1. Daily Log Returns & Volatility
Log returns are used for time-additivity:

$$R_{i,t} = \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right), \qquad \sigma_{\text{ann}} = \sigma_{\text{daily}} \times \sqrt{252}$$

### 2. Parametric (Variance-Covariance) VaR
Assumes portfolio returns are normally distributed:

$$\mu_p = w^T \mu, \qquad \sigma_p = \sqrt{w^T \Sigma w}, \qquad \text{VaR}_{1-\alpha} = V_0 \times (Z_{\alpha}\, \sigma_p - \mu_p)$$

where $Z_\alpha$ is the standard normal inverse CDF value (e.g. 1.645 at 95% confidence).

### 3. Historical Simulation VaR
Applies current portfolio weights to actual historical returns and takes the empirical percentile loss — no distributional assumption required:

$$L_{\text{hist}} = V_0 \times (1 - e^{R_{p,t}}), \qquad \text{VaR}_{1-\alpha} = \text{Percentile}(L_{\text{hist}}, \alpha \times 100)$$

### 4. Monte Carlo Simulation VaR
Generates 10,000 correlated return scenarios via Cholesky decomposition of the covariance matrix ($\Sigma = LL^T$), preserving inter-asset correlation in each simulated path:

$$R_{\text{sim}} = \mu + LZ, \qquad Z \sim N(0,1), \qquad \text{VaR}_{1-\alpha} = \text{Percentile}(L_{\text{sim}}, \alpha \times 100)$$

### 5. Expected Shortfall (CVaR)
Average loss conditional on exceeding the VaR threshold — the standard measure of tail risk:

$$\text{CVaR}_{1-\alpha} = E\left[L \mid L \ge \text{VaR}_{1-\alpha}\right]$$

---

## Project Structure

```
var-model/
│
├── data/
│   └── prices.csv              # Historical closing prices (5 years, 5 stocks)
│
├── notebooks/
│   └── var_analysis.ipynb      # Jupyter walkthrough notebook
│
├── reports/                    # Generated charts and reports
│   ├── correlation_heatmap.png
│   ├── portfolio_fan_chart.png
│   └── var_loss_distribution.png
│
├── src/
│   ├── config.py                # Portfolio settings and hyperparameters
│   ├── data_pull.py             # Ticker price downloader
│   ├── returns.py                # Log returns & volatility engine
│   ├── covariance.py             # Covariance matrix + heatmap plotting
│   ├── monte_carlo.py            # 10,000-scenario simulation engine
│   └── var_report.py             # Multi-method VaR calculation & visualization
│
├── tests/
│   └── test_var.py               # Unit tests for core calculations
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Getting Started

### Installation

```bash
git clone https://github.com/NankiKaur/var_monte_carlo.git
cd var-model
pip install -r requirements.txt
```

### Run

```bash
# Run unit tests
python -m unittest tests/test_var.py

# Run the full risk pipeline (console output + plots saved to reports/)
python -m src.run_pipeline
```

---

## Limitations & Next Steps

- Returns are modeled as normally distributed in the parametric and Monte Carlo methods; real markets exhibit fat tails and volatility clustering that a Student-t or GARCH-based simulation would capture more accurately.
- The model assumes static portfolio weights and a constant correlation structure over the estimation window; both tend to shift in stressed markets, which is precisely when accurate VaR matters most.
- Backtesting VaR breaches against realized returns (a Kupiec test or similar) would validate model accuracy out-of-sample — a natural extension of this work.

---

## License

MIT — see [LICENSE](LICENSE) for details.
