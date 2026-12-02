import pandas as pd

from data_loader import load_sales_data


def analyze_extreme_sales_patterns():

    df = load_sales_data()

    sales_df = df.dropna(subset=["sales_thousand_toman"]).copy()

    # Extract top 20 sales days
    top_days = sales_df.nlargest(20, "sales_thousand_toman").copy()

    # Extract bottom 20 positive sales days
    positive_sales = sales_df[sales_df["sales_thousand_toman"] > 0]

    bottom_days = positive_sales.nsmallest(20, "sales_thousand_toman").copy()

    print("\n========== TOP 20 DAYS BY MONTH ==========")
    print(top_days["month"].value_counts().sort_index())

    print("\n========== TOP 20 DAYS BY YEAR ==========")
    print(top_days["year"].value_counts().sort_index())

    print("\n========== BOTTOM 20 DAYS BY MONTH ==========")
    print(bottom_days["month"].value_counts().sort_index())

    print("\n========== BOTTOM 20 DAYS BY YEAR ==========")
    print(bottom_days["year"].value_counts().sort_index())

    print("\n========== TOP 20 MONTHLY SALES SUMMARY ==========")

    monthly_summary = top_days.groupby("month")["sales_thousand_toman"].agg(
        count="count", average="mean", total="sum"
    )

    print(monthly_summary.round(2))

    print("\n========== TOP 20 YEARLY SALES SUMMARY ==========")

    yearly_summary = top_days.groupby("year")["sales_thousand_toman"].agg(
        count="count", average="mean", total="sum"
    )

    print(yearly_summary.round(2))


if __name__ == "__main__":
    analyze_extreme_sales_patterns()
