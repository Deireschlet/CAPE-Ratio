import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import seaborn as sns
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
    Convert decimal date to pd.Timestamp.

    """

    year = int(val)
    month = int(round((val - year) * 100))  # take the fractional part * 100
    if month == 0:
        month = 1
    return pd.Timestamp(year=year, month=month, day=1)


def cape_regression(cape: pd.Series, returns: pd.Series, mode: int, threshold:float=None):
    """
    Run a linear regression of returns on log(CAPE), or split data for backtesting.

    Parameters
    ----------
    cape : pd.Series
        CAPE ratio (usually log-transformed).
    returns : pd.Series
        Return series (10Y real returns for Task 2, monthly for Task 3).
    mode : int
        0 = full regression (Task 2)
        1 = train/test split with percentile threshold (Task 3)
    threshold : float
        Percentile level (0–1) used to set the CAPE threshold when mode=1.

    Returns
    -------
    mode 0 -> model, r2score
    mode 1 -> model, X_test, y_test, theta

    Notes
    -----
    - Data is aligned on common dates before fitting.
    - Uses chronological 80/20 split when mode=1.
    - `theta` is the CAPE percentile threshold (in log scale).
    """

    # Align CAPE and returns on common dates
    aligned_index = cape.dropna().index.intersection(returns.dropna().index)
    X = cape.loc[aligned_index].to_frame(name="CAPE")  # keep as DataFrame, retain index
    y = returns.loc[aligned_index]

    if mode:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            shuffle=False
        )

        model = LinearRegression().fit(X_train, y_train)
        theta = np.percentile(X_train["CAPE"], threshold * 100)

        return model, X_test, y_test, theta

    else:
        model = LinearRegression().fit(X, y)
        r2score = model.score(X, y)
        return model, r2score


def plot_figure_1(
    real_returns: pd.Series,
    y_pred: np.ndarray,
    cape: pd.Series,
    alpha: float,
    beta: float,
    r2_score: float,
):
    """
    Plot actual vs. predicted 10-year real returns together with the CAPE ratio.

    Parameters
    ----------
    real_returns : pd.Series
        Actual 10-year real stock returns.
    y_pred : np.ndarray
        Model-predicted returns.
    cape : pd.Series
        CAPE ratio time series.
    alpha : float
        Regression intercept.
    beta : float
        Regression slope.
    r2_score : float
        Model R² score.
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


# Performance metrics (annualized)
def ann_return(monthly_rets: pd.Series) -> float:
    r = monthly_rets.dropna()
    if r.empty:
        return np.nan
    total = (1 + r).prod()
    years = len(r) / 12.0
    return total ** (1 / years) - 1

def ann_vol(monthly_rets: pd.Series) -> float:
    r = monthly_rets.dropna()
    return r.std(ddof=0) * np.sqrt(12)


def task_2(raw_data) -> None:
    """
    Task 2: Regress 10-year real stock returns on the CAPE ratio.

    Parameters
    ----------
    raw_data : pd.DataFrame
        Shiller dataset containing 'Price', 'Earnings', and 'Real Return'.

    Steps
    -----
    1. Compute CAPE ratio (Price / 10-year avg. real earnings)
    2. Take log(CAPE)
    3. Run linear regression of 10-year real returns on log(CAPE)
    4. Plot actual vs. predicted returns + CAPE ratio

    Returns
    -------
    None
    (Displays and saves figure)
    """
    real_annualized_10Y_return = raw_data["Real Return"]

    # Compute CAPE ratio
    cape_ratio = compute_cape(raw_data["Price"], raw_data["Earnings"])
    log_cape_ratio = np.log(cape_ratio)

    model, r2_score = cape_regression(log_cape_ratio, real_annualized_10Y_return, mode=0)

    alpha, beta = model.intercept_, model.coef_[0]

    # Keep feature names consistent with training (model was fit on DataFrame with column 'CAPE')
    y_pred = model.predict(log_cape_ratio.to_frame(name="CAPE"))

    print(f"α (intercept): {alpha:.4f}")
    print(f"β (slope): {beta:.4f}")
    print(f"R²: {r2_score:.4f}")

    plot_figure_1(real_annualized_10Y_return, y_pred, cape_ratio, alpha, beta, r2_score)


def task_3(raw_data) -> pd.DataFrame:
    """
    Test different CAPE thresholds and signal shifts.

    Parameters
    ----------
    raw_data : pd.DataFrame
        Shiller dataset

    Returns
    -------
    pd.DataFrame
        Results with columns: threshold, shift, strategy_return, strategy_vol, buy_hold_return, buy_hold_vol
    """

    monthly_returns = raw_data["Price.1"].pct_change().dropna()
    cape_ratio = compute_cape(raw_data["Price"], raw_data["Earnings"])
    log_cape_ratio = np.log(cape_ratio)

    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # percentiles
    shifts = [1, 12, 24, 60 ,120]  # months

    results = []

    for threshold in thresholds:
        for shift in shifts:
            try:
                model, X_test, y_test, theta = cape_regression(
                    log_cape_ratio, monthly_returns, mode=1, threshold=threshold
                )

                # Generate signals
                signal = (log_cape_ratio <= theta).astype(float)
                weights = signal.shift(shift)

                common_idx = weights.dropna().index.intersection(monthly_returns.dropna().index)
                weights_aligned = weights.loc[common_idx]
                monthly_returns_aligned = monthly_returns.loc[common_idx]

                # returns
                strat_returns = weights_aligned * monthly_returns_aligned
                strat_ret_test = strat_returns.loc[X_test.index[0]:]
                buy_hold_test = monthly_returns_aligned.loc[X_test.index[0]:]

                # metrics
                strat_ann_ret = ann_return(strat_ret_test)
                strat_ann_vol = ann_vol(strat_ret_test)
                bh_ann_ret = ann_return(buy_hold_test)
                bh_ann_vol = ann_vol(buy_hold_test)

                results.append({
                    'threshold': threshold,
                    'shift': shift,
                    'cape_level': np.exp(theta),
                    'strategy_return': strat_ann_ret,
                    'strategy_vol': strat_ann_vol,
                    'buy_hold_return': bh_ann_ret,
                    'buy_hold_vol': bh_ann_vol,
                    'excess_return': strat_ann_ret - bh_ann_ret
                })

            except Exception as e:
                print(f"Error with threshold={threshold}, shift={shift}: {e}")
                continue

    results_df = pd.DataFrame(results)
    return results_df


def plot_grid_search_results(results_df: pd.DataFrame) -> None:
    """
    Plot strategy returns for all threshold/shift combinations.
    Drops rows where any return value is zero.

    Parameters
    ----------
    results_df : pd.DataFrame
        Results from task_3_grid_search
    """

    # Drop rows where any return is zero
    clean_df = results_df[
        (results_df['strategy_return'] != 0) &
        (results_df['buy_hold_return'] != 0)
        ].copy()

    print(f"Plotting {len(clean_df)} combinations (dropped {len(results_df) - len(clean_df)} zero-return cases)")

    # Create pivot table for strategy returns
    strategy_pivot = clean_df.pivot(index='threshold', columns='shift', values='strategy_return')

    # Create single plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Strategy returns heatmap
    sns.heatmap(strategy_pivot * 100, annot=True, fmt='.1f', cmap='RdYlGn',
                center=0, ax=ax, cbar_kws={'label': 'Annual Return (%)'})
    ax.set_title('CAPE Strategy Returns (%)')
    ax.set_xlabel('Shift (months)')
    ax.set_ylabel('Threshold (percentile)')

    plt.tight_layout()
    plt.savefig("data/strategy_returns_heatmap.png", dpi=300, bbox_inches="tight")
    plt.show()
