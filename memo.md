# Memo — Siegel (2016), *The Shiller CAPE Ratio: A New Look*

## Purpose
Evaluate whether Shiller’s CAPE (price ÷ 10-yr average of *real* EPS) still forecasts decade-ahead *real* equity returns, and whether recent GAAP changes make CAPE **too pessimistic** unless we replace GAAP earnings with alternative measures or adjust for dividends via a total-return portfolio (TRP).

---

## Core Question & Claim
Shiller–Campbell’s result—regressing **10-yr forward real returns** on **log(CAPE)**—remains statistically strong (≈ one-third of variance explained). But because **post-1990 GAAP rules** (mark-to-market, impairments) make “reported EPS” crash in recessions, the **10-yr average EPS** used by CAPE is depressed for years, **inflating CAPE** and **biasing forecasts downward**. Using **NIPA after-tax corporate profits per share** (BEA) or **S&P Operating EPS**, and/or computing CAPE on a **TRP**, improves both **fit** and **forecast levels**.

---

## Data & Constructs
- **Baseline CAPE:** Real price ÷ 10-yr average of real **reported EPS**; dependent variable is the **annualized** 10-yr real total return from month *t*.  
- **TRP CAPE:** CAPE on a **total-return index** with “**scale-adjusted EPS**” (dividends reinvested), fixing payout shifts (dividends → buybacks).  
- **Earnings definitions:**  
  1. GAAP **reported EPS** (Shiller’s choice)  
  2. **S&P Operating EPS** (excludes one-offs)  
  3. **NIPA profits per share** (BEA national accounts; constructed using S&P divisor and splicing for early years)

---

## Methodology
- Estimate regressions:  
  \[
  \text{10y fwd real return}_{t} = \alpha + \beta \log(\text{CAPE}_{t}) + \varepsilon_{t}
  \]  
  across six variants: {Reported, Operating, NIPA} × {Price-index CAPE, TRP CAPE}.  
- Compare **R²** (goodness-of-fit) and **implied 10-yr return as of Jan 2015**.  
- Diagnose EPS volatility: show that **reported EPS** collapses much more than NIPA in recessions (–92% vs –53% in 2008–09).

---

## Results
- **Predictive fit (1881–2014, Table 3):**  
  - Reported/Price CAPE: R² ≈ 35%  
  - Operating/Price CAPE: R² ≈ 36%  
  - **NIPA/Price CAPE: R² ≈ 40% (best)**  
- **Level (Jan-2015 10-yr forecast):**  
  - Reported/Price: **2.20%** → Reported/TRP: **2.81%**  
  - Operating/Price: **2.92%** → Operating/TRP: **3.66%**  
  - **NIPA/Price: 4.41% → NIPA/TRP: 5.25%**  
- Historical real equity return ≈ 6.7% — so NIPA/TRP CAPE narrows the pessimism gap by ~3 pps.

---

## Interpretation
1. **CAPE still works:** Higher CAPE → lower subsequent 10-yr real returns; R² ~ one-third to two-fifths depending on variant.  
2. **Measurement matters:** GAAP changes since the 1990s inflate CAPE in downturns; NIPA per-share profits give the most stable denominator and best R².  
3. **TRP CAPE:** Fixes payout drift, modestly raising forecasts and reducing overvaluation signals (2015 overvaluation falls from 54.6% to 40.0%).  

---

## Critical Appraisal
**Strengths**
- Pinpoints accounting-driven denominator bias.  
- Validates with Operating EPS and NIPA profits.  
- Clear comparative framework (six variants, Table 3).  
- TRP CAPE addresses structural payout shifts.

**Caveats**
- **NIPA per-share** requires divisor/splicing — introduces modeling choices.  
- Coverage mismatch: NIPA ≠ S&P 500 exactly.  
- **Aggregation bias** in index EPS (large individual losses) not corrected.  
- Potential **regime shifts** not deeply tested (full-sample 1881–2014).

---

## Bottom Line

CAPE remains a **powerful long-horizon predictor**, but **“E” matters**. Using **NIPA profits per share** (and optionally **TRP CAPE**) **improves explanatory power and raises forecasted returns**, correcting the downward bias from modern GAAP accounting.  
**For Jan-2015:** forecast rises from **2.20% (Reported/Price)** to **5.25% (NIPA/TRP)** — still below the long-run 6.7% average, but far less dire.

## References

Siegel, J. J. (2016). The Shiller CAPE Ratio: A New Look. Financial Analysts Journal, 72(3), 41–50. https://doi.org/10.2469/faj.v72.n3.1

---

## Disclaimer

This repository contains a replication and educational implementation of methods described in Siegel (2016).  
All rights to the original paper remain with the author and publisher.  
