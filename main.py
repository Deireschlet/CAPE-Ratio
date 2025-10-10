import pandas as pd
import sys

from helper import parse_decimal_date, task_2, task_3, plot_grid_search_results


def main():
    try:
        #load data and set date index
        raw_data = pd.read_excel("data/ie_data.xls", sheet_name="Data", skiprows=7)
        raw_data = raw_data.dropna(subset=["Date"]).copy()
        raw_data["Date"] = raw_data["Date"].apply(parse_decimal_date)
        raw_data = raw_data.set_index("Date")
    except Exception as e:
        print(f"Error during data preprocessing: {e}")
        sys.exit()

    try:
        print("Running Task 2...")
        task_2(raw_data)
    except Exception as e:
        print(f"[ERROR] Task 2 failed:\n {e}")

    try:
        print("\nRunning Grid Search...")
        results = task_3(raw_data)
        plot_grid_search_results(results)
        results.to_excel("data/grid_search_results.xlsx")

    except Exception as e:
        print(f"[ERROR] Task 3 failed:\n {e}")

if __name__ == "__main__":
    main()
