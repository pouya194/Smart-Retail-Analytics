import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_sales_data


def analyze_daily_sales_distribution():
    df = load_sales_data()
    print("\n========== DATAFRAME COLUMNS ==========")
    print(df.columns.tolist())

    print("\n========== FIRST 5 ROWS ==========")
    print(df.head().to_string())

    print("\n========== DAILY SALES DISTRIBUTION ==========")

    sales = df["sales_thousand_toman"].dropna()

    print("\nBasic Statistics:")
    print(sales.describe())

    print("\nSkewness:")
    print(sales.skew())

    print("\nKurtosis:")
    print(sales.kurtosis())

    print("\nSales Percentiles:")
    print(sales.quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]))

    plt.figure(figsize=(12, 6))
    plt.hist(sales, bins=30, edgecolor="black")

    plt.title("Daily Sales Distribution")
    plt.xlabel("Sales (Thousand Toman)")
    plt.ylabel("Number of Days")

    plt.tight_layout()
    plt.savefig("outputs/daily_sales_distribution.png")
    plt.close()

    print("\nChart saved: daily_sales_distribution.png")


if __name__ == "__main__":
    analyze_daily_sales_distribution()
