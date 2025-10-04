import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def compute_cape(real_price: pd.Series, real_earnings: pd.Series, window: int = 120) -> pd.Series:
    """
    Compute CAPE ratio.
    
    Parameters
    ----------
    real_price : pd.Series
        Time series of inflation-adjusted index prices (monthly).
    real_earnings : pd.Series
        Time series of inflation-adjusted EPS (monthly).
    window : int, default=120
        Rolling window length in months (10 years).
    
    Returns
    -------
    pd.Series
        CAPE ratio time series (aligned with input).
    """
    rolling_avg_earnings = real_earnings.rolling(window=window, min_periods=window).mean()
    cape = real_price / rolling_avg_earnings
    return cape.dropna()


def parse_decimal_date(val):
    """
    Convert decimal date (e.g., 2023.25) to pd.Timestamp.

    """

    year = int(val)
    month = int(round((val - year) * 100))  # take the fractional part * 100
    if month == 0:
        month = 1
    return pd.Timestamp(year=year, month=month, day=1)


def cape_regression(cape: pd.Series, returns: pd.Series):
    """
    Perform linear regression of real returns on log(CAPE).

    Parameters
    ----------
    cape : pd.Series
        CAPE ratio time series.
    returns : pd.Series
        Real annualized 10-year return time series.

    Returns
    -------
    model : LinearRegression
        Fitted linear regression model.
    X : pd.Series
        Aligned log(CAPE) values used in regression.
    y : pd.Series
        Aligned real returns used in regression.
    """

    # align index of X and y before regression
    aligned_index = cape.dropna().index.intersection(returns.dropna().index)

    X = cape.loc[aligned_index].values.reshape(-1, 1)
    y = returns.dropna().loc[aligned_index].values

    model = LinearRegression().fit(X, y)
    r2score = model.score(X, y)

    return model, r2score

def plot_figure_1(real_returns, y_pred, cape, alpha, beta, r2_score):
    """
    Plot Figure 1: Actual vs Forecast returns and CAPE ratio.
    """

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                   gridspec_kw={'height_ratios':[2,1]})

    # Top plot: Actual vs Forecast returns
    ax1.plot(real_returns.index[129:], real_returns.values[129:] * 100, label="Actual Returns", color="navy")
    ax1.plot(cape.index, y_pred * 100, label="Forecast Returns", color="black", linestyle="--")
    ax1.set_ylabel("Real Stock Returns (%)")
    ax1.legend(loc="upper right")
    ax1.set_title("CAPE-based Forecast vs Actual 10-Year Real Returns")

    # Add regression info text box
    if alpha is not None and beta is not None:
        textstr = f"Forecast Parameters:\nα (Intercept): {alpha:.3f}\nβ (Slope): {beta:.3f}"
        if r2_score is not None:
            textstr += f"\nR²: {r2_score:.3f}"
        ax1.text(0.02, 0.95, textstr, transform=ax1.transAxes,
                 fontsize=10, verticalalignment="top",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

    # Bottom plot: CAPE ratio
    ax2.plot(cape.index, cape.values,
             label="CAPE Ratio", color="steelblue")
    mean_cape = cape.mean()
    ax2.axhline(mean_cape, color="black", linestyle="--", label="Mean")
    ax2.set_ylabel("CAPE Ratio")
    ax2.set_xlabel("Year")
    ax2.legend(loc="upper left")

    # Trim start to overlap, but allow forecast to go to end of CAPE
    valid_start = max(real_returns.dropna().index.min(), cape.dropna().index.min())
    valid_end = cape.dropna().index.max()
    ax1.set_xlim([valid_start, valid_end])

    plt.savefig("data/Figure_1.png", dpi=600, bbox_inches="tight")
    plt.tight_layout()
    plt.show()


