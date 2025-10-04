import pandas as pd
import numpy as np

from helper import compute_cape, parse_decimal_date, cape_regression, plot_figure_1


def main():
    raw_data = pd.read_excel("data/ie_data.xls", sheet_name="Data", skiprows=7)

    raw_data = raw_data.dropna(subset=["Date"]).copy()
    raw_data["Date"] = raw_data["Date"].apply(parse_decimal_date)
    raw_data = raw_data.set_index("Date")

    real_annualized_10Y_return = raw_data["Real Return"]

    # Compute CAPE ratio
    cape_ratio = compute_cape(raw_data["Price"], raw_data["Earnings"])
    log_cape_ratio = np.log(cape_ratio)

    model, r2_score = cape_regression(log_cape_ratio, real_annualized_10Y_return)

    alpha, beta = model.intercept_, model.coef_[0]

    y_pred = model.predict(log_cape_ratio.values.reshape(-1, 1))

    plot_figure_1(real_annualized_10Y_return, y_pred, cape_ratio, alpha, beta, r2_score)


if __name__ == "__main__":
    main()
