# CAPE Ratio Regression

This repository replicates the analysis of the **Cyclically Adjusted Price/Earnings (CAPE) ratio**, following Siegel & Shiller (2018).  
It runs a regression of **10-year forward real stock returns** on the log of the CAPE ratio and visualizes the relationship as in *Figure 1* of the paper.

---

## Features
- Compute the **CAPE ratio** from Shiller’s historical dataset:
  - Real Price (inflation-adjusted S&P price index)
  - Real Earnings (inflation-adjusted EPS, 10-year average)
- Use the **10-Year Annualized Real Return** (forward-looking, provided in the dataset)
- Run an **OLS regression**:
  \[
  R_{t,t+120} = \alpha + \beta \cdot \log(\text{CAPE}_t) + \varepsilon_t
  \]
- Plot:
  - Actual vs forecasted 10-year real returns
  - CAPE ratio with its long-term mean
  - Regression summary box with α, β, and R²

---

## Requirements

- Python **3.12**  
- Dependencies are managed with [**uv**](https://github.com/astral-sh/uv) via `pyproject.toml`.  
- A `requirements.txt` is included for compatibility with standard `pip`.

---

## Setup

### Using uv (recommended)

With uv you don’t need to manually create or activate a virtual environment. Just run:

```bash
uv run main.py
```

### Using pip

```
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python main.py
```

## References & Disclaimer

This project implements and extends methods described in:

Siegel, J. J. (2016). The Shiller CAPE Ratio: A New Look. Financial Analysts Journal, 72(3), 41–50. https://doi.org/10.2469/faj.v72.n3.1

All rights to the original paper remain with the author and publisher. 