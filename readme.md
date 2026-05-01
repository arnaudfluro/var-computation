# VaR Calculator — MicroStrategy (MSTR)

This project was built to demonstrate my proficiency in Python, PySpark, and financial risk modeling; specifically the computation of Value at Risk (VaR) using three distinct methods. It reflects both my data engineering background and my ability to pick up domain knowledge (quantitative finance) and implement it from scratch.

---

## What is VaR?

**Value at Risk (VaR)** is a financial risk measure that answers:

> "What is the maximum loss I can expect with X% probability over a given time horizon?"

Example: A VaR 95% of -7.9% on a $100 position means:
- 95% of days, the loss will not exceed $7.90
- 5% of days, the loss could exceed $7.90

---

## The Three Methods

### 1. Historical VaR
Uses the empirical distribution of past returns. Takes the 5th percentile of observed daily returns.

Pros: No distributional assumptions, captures real market behavior
Cons: Dependent on the historical window, cannot capture unseen market regimes

### 2. Analytical VaR (Parametric)
Assumes returns follow a normal distribution and uses the closed-form formula:

```
VaR_95% = mu - 1.645 * sigma
```

Pros: Fast, computationally efficient, easy to scale  
Cons: Underestimates tail risk, poor performance during market crashes

### 3. Monte Carlo VaR
Generates N random return scenarios from N(mu, sigma) and takes the 5th percentile:

```
r_simulated = mu + sigma * epsilon,  epsilon ~ N(0,1)
```

Pros: Flexible, captures a wide range of scenarios, scales well with PySpark  
Cons: Computationally expensive, results vary slightly between runs

---

## Results on MSTR (5 years of data)

| Method | VaR 95% | Max loss on $100 |
|---|---|---|
| Historical | -7.91% | $7.91 |
| Analytical | -9.21% | $9.21 |
| Monte Carlo | -9.24% | $9.24 |

MSTR exhibits extreme volatility due to its Bitcoin exposure.

Why Historical VaR < Analytical ≈ Monte Carlo? MSTR has a positive skew, more extreme gains than losses. The analytical and Monte Carlo methods assume a symmetric normal distribution, which overestimates downside risk. The historical method captures the true asymmetry of the returns.

---

## Project Structure

```
var_project/
├── src/
│   ├── fetch_data.py            # Fetches 5Y historical prices via yfinance
│   ├── prepare_data.py          # Cleans data and computes daily returns
│   ├── compute_var_pandas.py    # VaR: Historical, Analytical, Monte Carlo (Pandas)
│   ├── compute_var_spark.py     # VaR: Historical, Analytical, Monte Carlo (PySpark)
│   └── visualize.py             # Distribution plot + VaR comparison chart
├── tests/
│   └── test_var.py              # Unit tests with pytest
├── conftest.py                  # Conf test to detect the root for pytest
├── main.py                      # Pipeline orchestrator
├── pyproject.toml               # uv project config and dependencies
└── README.md
```

---

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the project
git clone https://github.com/your-username/var-project.git
cd var-project

# Install dependencies
uv sync

# Run the project
uv run main.py
```

---
## Launch test
```bash
# Run the tests
uv run pytest tests/ -v
```
---

## Requirements

- Python 3.13+
- Java 17+ (required for PySpark)
- Dependencies managed via uv / pyproject.toml:
  - `yfinance` — market data API
  - `pandas` — data manipulation
  - `numpy` — numerical computing
  - `matplotlib` — visualization
  - `pyspark` — distributed computing
  - `pytest` — unit testing (in progress)

---
