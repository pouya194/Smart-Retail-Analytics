import pandas as pd
from pathlib import Path

from data_loader import load_sales_data

BASE_DIR = Path(__file__).resolve().parent

CALENDAR_FILE = BASE_DIR / "data" / "calendar" / "calendar_all_years.csv"


def analyze_top_sales_events():

    # Load datasets
    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    # Select top 20 sales days
    top_days = (
        sales_df.dropna(subset=["sales_thousand_toman"])
        .nlargest(20, "sales_thousand_toman")
        .copy()
    )

    # Normalize date formats
    top_days["calendar_date"] = top_days["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_df["date"] = calendar_df["date"].astype(str)

    # Aggregate multiple calendar events on the same date
    calendar_summary = (
        calendar_df.groupby("date")
        .agg(
            event_titles=("title_fa", lambda x: " | ".join(x.dropna().unique())),
            event_titles_en=("title_en", lambda x: " | ".join(x.dropna().unique())),
            is_holiday=("is_holiday", "max"),
            categories=("categories", lambda x: " | ".join(x.dropna().unique())),
            source_types=("source_type", lambda x: " | ".join(x.dropna().unique())),
        )
        .reset_index()
    )

    # Merge sales and calendar data
    result = top_days.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    # Handle dates without calendar events
    result["is_holiday"] = result["is_holiday"].fillna(False)

    result["event_titles"] = result["event_titles"].fillna("No registered event")

    result["categories"] = result["categories"].fillna("No registered category")

    # Display results
    print("\n========== TOP 20 SALES DAYS WITH EVENTS ==========")

    columns = [
        "jalali_date",
        "sales_thousand_toman",
        "is_holiday",
        "event_titles",
        "categories",
    ]

    print(result[columns].to_string(index=False))

    print("\n========== HOLIDAY SUMMARY ==========")

    print(
        result["is_holiday"]
        .value_counts()
        .rename(index={True: "Holiday", False: "Regular Day"})
    )

    print("\n========== EVENT SUMMARY ==========")

    event_days = result[result["event_titles"] != "No registered event"]

    print("Days with registered events:", len(event_days))
    print("Days without registered events:", len(result) - len(event_days))

    print("\n========== HOLIDAY SALES SUMMARY ==========")

    print(
        result.groupby("is_holiday")["sales_thousand_toman"]
        .agg(["count", "mean", "median", "sum"])
        .round(2)
    )


if __name__ == "__main__":
    analyze_top_sales_events()
