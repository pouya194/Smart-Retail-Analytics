import pandas as pd

from data_loader import load_sales_data


def analyze_extreme_sales_days():

    df = load_sales_data()

    # Remove missing sales records
    sales_df = df.dropna(subset=["sales_thousand_toman"]).copy()

    print("\n========== TOP 20 SALES DAYS ==========")

    top_days = sales_df.sort_values(by="sales_thousand_toman", ascending=False).head(20)

    print(
        top_days[["jalali_date", "weekday", "sales_thousand_toman"]].to_string(
            index=False
        )
    )

    print("\n========== BOTTOM 20 POSITIVE SALES DAYS ==========")

    positive_sales = sales_df[sales_df["sales_thousand_toman"] > 0]

    bottom_days = positive_sales.sort_values(
        by="sales_thousand_toman", ascending=True
    ).head(20)

    print(
        bottom_days[["jalali_date", "weekday", "sales_thousand_toman"]].to_string(
            index=False
        )
    )

    print("\n========== EXTREME SALES SUMMARY ==========")

    print("Top 20 Average:", round(top_days["sales_thousand_toman"].mean(), 2))

    print("Bottom 20 Average:", round(bottom_days["sales_thousand_toman"].mean(), 2))


if __name__ == "__main__":
    analyze_extreme_sales_days()
