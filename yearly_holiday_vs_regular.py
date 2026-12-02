import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu
from data_loader import load_sales_data

BASE_DIR = Path(__file__).resolve().parent

CALENDAR_FILE = BASE_DIR / "data" / "calendar" / "calendar_all_years.csv"


def analyze_yearly_holiday_vs_regular():

    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    sales_df = sales_df.dropna(subset=["sales_thousand_toman"]).copy()

    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_summary = (
        calendar_df.groupby("date")
        .agg(is_holiday=("is_holiday", "max"), event_count=("title_fa", "nunique"))
        .reset_index()
    )

    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)

    # Compare only holidays and regular days
    df["day_type"] = df["is_holiday"].map({True: "Holiday", False: "Non-Holiday"})

    summary = df.pivot_table(
        index="year",
        columns="day_type",
        values="sales_thousand_toman",
        aggfunc=["mean", "count"],
    )

    print("\n========== YEARLY HOLIDAY VS NON-HOLIDAY ==========")
    print(summary.to_string())

    # Calculate yearly percentage difference
    averages = df.pivot_table(
        index="year", columns="day_type", values="sales_thousand_toman", aggfunc="mean"
    )

    averages["holiday_difference_pct"] = (
        (averages["Holiday"] - averages["Non-Holiday"]) / averages["Non-Holiday"] * 100
    )

    print("\n========== HOLIDAY SALES ADVANTAGE BY YEAR ==========")
    print(averages.round(2).to_string())

    print("\n========== OVERALL RESULT ==========")

    print(
        "Years with higher holiday sales:",
        (averages["holiday_difference_pct"] > 0).sum(),
    )

    print(
        "Years with lower holiday sales:",
        (averages["holiday_difference_pct"] < 0).sum(),
    )

    # Save results
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    averages.to_csv(output_dir / "yearly_holiday_sales_advantage.csv")

    print("\nResults saved successfully.")


def analyze_holiday_sales_by_month():

    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    sales_df = sales_df.dropna(subset=["sales_thousand_toman"]).copy()

    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_summary = (
        calendar_df.groupby("date").agg(is_holiday=("is_holiday", "max")).reset_index()
    )

    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)

    df["day_type"] = df["is_holiday"].map({True: "Holiday", False: "Non-Holiday"})

    summary = df.pivot_table(
        index="month",
        columns="day_type",
        values="sales_thousand_toman",
        aggfunc=["mean", "count"],
    )

    averages = df.pivot_table(
        index="month", columns="day_type", values="sales_thousand_toman", aggfunc="mean"
    )

    averages["holiday_difference_pct"] = (
        (averages["Holiday"] - averages["Non-Holiday"]) / averages["Non-Holiday"] * 100
    )

    print("\n========== HOLIDAY VS NON-HOLIDAY BY MONTH ==========")
    print(summary.round(2).to_string())

    print("\n========== MONTHLY HOLIDAY SALES ADVANTAGE ==========")
    print(averages.round(2).to_string())

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    averages.to_csv(output_dir / "monthly_holiday_sales_advantage.csv")

    print("\nResults saved successfully.")


def analyze_monthly_holiday_reliability():

    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    sales_df = sales_df.dropna(subset=["sales_thousand_toman"]).copy()

    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_summary = (
        calendar_df.groupby("date").agg(is_holiday=("is_holiday", "max")).reset_index()
    )

    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)

    df["day_type"] = df["is_holiday"].map({True: "Holiday", False: "Non-Holiday"})

    summary = (
        df.groupby(["month", "day_type"])["sales_thousand_toman"]
        .agg(
            recorded_days="count",
            average_sales="mean",
            median_sales="median",
            standard_deviation="std",
            minimum_sales="min",
            maximum_sales="max",
        )
        .round(2)
    )

    print("\n========== MONTHLY HOLIDAY DATA RELIABILITY ==========")
    print(summary.to_string())

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    summary.to_csv(output_dir / "monthly_holiday_reliability.csv")

    print("\nReliability analysis saved successfully.")


def analyze_monthly_holiday_significance():

    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    sales_df = sales_df.dropna(subset=["sales_thousand_toman"]).copy()

    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_summary = (
        calendar_df.groupby("date").agg(is_holiday=("is_holiday", "max")).reset_index()
    )

    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)

    results = []

    for month in sorted(df["month"].unique()):

        month_df = df[df["month"] == month]

        holiday_sales = month_df.loc[month_df["is_holiday"], "sales_thousand_toman"]

        non_holiday_sales = month_df.loc[
            ~month_df["is_holiday"], "sales_thousand_toman"
        ]

        if len(holiday_sales) < 2 or len(non_holiday_sales) < 2:
            continue

        test_result = mannwhitneyu(
            holiday_sales, non_holiday_sales, alternative="two-sided", method="auto"
        )

        results.append(
            {
                "month": month,
                "holiday_days": len(holiday_sales),
                "non_holiday_days": len(non_holiday_sales),
                "holiday_median": holiday_sales.median(),
                "non_holiday_median": non_holiday_sales.median(),
                "u_statistic": test_result.statistic,
                "p_value": test_result.pvalue,
            }
        )

    results_df = pd.DataFrame(results)

    # Bonferroni correction for 12 monthly tests
    results_df["adjusted_p_value"] = (results_df["p_value"] * 12).clip(upper=1.0)

    results_df["significant"] = results_df["adjusted_p_value"] < 0.05

    results_df["sample_warning"] = results_df["holiday_days"] < 10

    print("\n========== MONTHLY MANN-WHITNEY U TEST ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n========== STATISTICAL SUMMARY ==========")

    print("Significant months after correction:", results_df["significant"].sum())

    print("Months with fewer than 10 holiday days:", results_df["sample_warning"].sum())

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(output_dir / "monthly_holiday_significance.csv", index=False)

    print("\nStatistical analysis saved successfully.")


def analyze_weekday_holiday_impact():

    sales_df = load_sales_data()
    calendar_df = pd.read_csv(CALENDAR_FILE)

    sales_df = sales_df.dropna(subset=["sales_thousand_toman", "weekday"]).copy()

    sales_df["calendar_date"] = sales_df["jalali_date"].str.replace(
        "/", "-", regex=False
    )

    calendar_summary = (
        calendar_df.groupby("date").agg(is_holiday=("is_holiday", "max")).reset_index()
    )

    df = sales_df.merge(
        calendar_summary,
        left_on="calendar_date",
        right_on="date",
        how="left",
        validate="many_to_one",
    )

    df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)

    df["day_type"] = df["is_holiday"].map({True: "Holiday", False: "Non-Holiday"})

    # Descriptive statistics
    summary = (
        df.groupby(["weekday", "day_type"])["sales_thousand_toman"]
        .agg(
            recorded_days="count",
            average_sales="mean",
            median_sales="median",
            standard_deviation="std",
        )
        .round(2)
    )

    print("\n========== WEEKDAY HOLIDAY SALES COMPARISON ==========")
    print(summary.to_string())

    # Statistical tests for each weekday
    results = []

    for weekday in sorted(df["weekday"].unique()):

        weekday_df = df[df["weekday"] == weekday]

        holiday_sales = weekday_df.loc[weekday_df["is_holiday"], "sales_thousand_toman"]

        non_holiday_sales = weekday_df.loc[
            ~weekday_df["is_holiday"], "sales_thousand_toman"
        ]

        if len(holiday_sales) < 2 or len(non_holiday_sales) < 2:
            continue

        test_result = mannwhitneyu(
            holiday_sales, non_holiday_sales, alternative="two-sided", method="auto"
        )

        results.append(
            {
                "weekday": weekday,
                "holiday_days": len(holiday_sales),
                "non_holiday_days": len(non_holiday_sales),
                "holiday_median": holiday_sales.median(),
                "non_holiday_median": non_holiday_sales.median(),
                "p_value": test_result.pvalue,
            }
        )

    results_df = pd.DataFrame(results)

    if not results_df.empty:

        number_of_tests = len(results_df)

        results_df["adjusted_p_value"] = (results_df["p_value"] * number_of_tests).clip(
            upper=1.0
        )

        results_df["significant"] = results_df["adjusted_p_value"] < 0.05

        print("\n========== WEEKDAY MANN-WHITNEY TEST ==========")
        print(results_df.round(4).to_string(index=False))

        print("\nSignificant weekdays after correction:")
        print(results_df["significant"].sum())

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    summary.to_csv(output_dir / "weekday_holiday_sales_comparison.csv")

    if not results_df.empty:
        results_df.to_csv(output_dir / "weekday_holiday_significance.csv", index=False)

    print("\nWeekday analysis saved successfully.")


if __name__ == "__main__":
    df = load_sales_data()

    print("\n========== AVAILABLE SALES COLUMNS ==========")
    print(df.columns.tolist())

    print("\n========== DATA SAMPLE ==========")
    print(df.head())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

if __name__ == "__main__":
    analyze_yearly_holiday_vs_regular()
    analyze_holiday_sales_by_month()
    analyze_monthly_holiday_reliability()
    analyze_monthly_holiday_significance()
    analyze_weekday_holiday_impact()
