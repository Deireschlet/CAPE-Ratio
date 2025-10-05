# 📈 CAPE Ratio Analysis

A Python project for analyzing the **Cyclically Adjusted Price-to-Earnings (CAPE) ratio** and its relationship with long-term stock returns. This tool uses historical S&P 500 data to explore whether CAPE can predict future market performance.

## What Does This Do?

This project runs two main analyses:

**Task 2**: Predicts 10-year forward stock returns based on current CAPE levels using linear regression. Shows how well log(CAPE) can forecast future returns and generates a visualization comparing actual vs. predicted returns.

**Task 3**: Backtests a simple trading strategy that uses CAPE as a signal - basically investing in stocks when CAPE is below a threshold (indicating potential undervaluation) and sitting in cash otherwise.

The computations handle all the heavy lifting - calculating rolling 10-year earnings averages, adjusting for inflation, running regressions, and computing performance metrics.

## Getting Started

### Prerequisites

- Python 3.12+
- Your dataset (Excel file) should be in `data/ie_data.xls`

### Installation & Running

You have two options depending on your preferred package manager:

#### Option 1: Using uv (recommended)

If you're using [uv](https://github.com/astral-sh/uv), it's super simple:

```bash
uv run main.py
```

That's it! `uv` handles everything automatically - no manual virtual environment setup needed.

#### Option 2: Using pip

If you prefer traditional pip:

```
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python main.py
```

## What You'll Get

When you run the script, you'll see:

- **Task 2 results**: Regression coefficients (α, β) and R² score showing how well CAPE predicts returns
- **A visualization** (`data/Figure_1.png`) with:
  - Actual vs. forecasted 10-year returns
  - CAPE ratio over time with its historical mean
- **Task 3 results**: Performance metrics comparing a CAPE-based strategy vs. buy-and-hold

## Project Structure

- `main.py` - Entry point that loads data and orchestrates the analysis
- `helper.py` - All the computation logic (CAPE calculation, regression, backtesting, plotting)
- `data/` - Where your input data lives and output figures are saved
- `requirements.txt` - Dependencies for pip users
- `pyproject.toml` + `uv.lock` - Dependencies for uv users


## References & Disclaimer

This project implements and extends methods described in:

Siegel, J. J. (2016). The Shiller CAPE Ratio: A New Look. Financial Analysts Journal, 72(3), 41–50. https://doi.org/10.2469/faj.v72.n3.1

All rights to the original paper remain with the author and publisher. 