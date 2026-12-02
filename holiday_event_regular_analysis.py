import pandas as pd
from pathlib import Path

from data_loader import load_sales_data

BASE_DIR = Path(__file__).resolve().parent

CALENDAR_FILE = BASE_DIR / "data" / "calendar" / "calendar_all_years.csv"


def analyze_holiday_event_regular_days():

    # Load datasets
    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    # Keep only days with recorded sales
    sales_df = sales_df.dropna(subset=["sales_thousand_toman"]).copy()

    # Normalize dates
    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    # Aggregate calendar information by date
    calendar_summary = (
        calendar_df.groupby("date")
        .agg(
            is_holiday=("is_holiday", "max"),
            event_count=("title_fa", "nunique"),
            event_titles=("title_fa", lambda x: " | ".join(x.dropna().unique())),
        )
        .reset_index()
    )

    # Merge sales and calendar
    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    # Fill missing calendar information
    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)
    df["event_count"] = df["event_count"].fillna(0).astype(int)

    # Classify days
    conditions = [df["is_holiday"], (~df["is_holiday"]) & (df["event_count"] > 0)]

    choices = ["Holiday", "Non-Holiday Event"]

    df["day_category"] = pd.Series("Regular Day", index=df.index)

    df.loc[conditions[0], "day_category"] = choices[0]
    df.loc[conditions[1], "day_category"] = choices[1]

    # Overall comparison
    print("\n========== DAY CATEGORY COMPARISON ==========")

    summary = df.groupby("day_category")["sales_thousand_toman"].agg(
        recorded_days="count",
        average_sales="mean",
        median_sales="median",
        total_sales="sum",
        standard_deviation="std",
    )

    print(summary.round(2))

    # Percentage difference compared with regular days
    regular_average = summary.loc["Regular Day", "average_sales"]

    summary["difference_vs_regular_pct"] = (
        (summary["average_sales"] - regular_average) / regular_average * 100
    )

    print("\n========== SALES DIFFERENCE VS REGULAR DAYS ==========")

    print(summary[["average_sales", "difference_vs_regular_pct"]].round(2))

    # Yearly comparison
    print("\n========== YEARLY DAY CATEGORY COMPARISON ==========")

    yearly_summary = df.pivot_table(
        index="year",
        columns="day_category",
        values="sales_thousand_toman",
        aggfunc=["mean", "count"],
    )

    print(yearly_summary.round(2))

    # Save results
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    summary.to_csv(output_dir / "holiday_event_regular_summary.csv")

    yearly_summary.to_csv(output_dir / "yearly_holiday_event_regular.csv")

    print("\nAnalysis files saved successfully.")


if __name__ == "__main__":
    analyze_holiday_event_regular_days()
