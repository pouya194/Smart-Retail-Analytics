from pathlib import Path
import warnings

import matplotlib
from business_recommendations import generate_business_recommendations
from business_scorecard import generate_business_scorecard

matplotlib.use("Agg")
from monthly_forecasting import run_monthly_forecasting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inflation_analysis import (
    load_cpi_data,
    add_real_sales,
    analyze_yearly_real_sales,
    analyze_yearly_average_real_sales,
    analyze_weekday_real_sales,
    analyze_weekday_real_sales_by_year,
    analyze_monthly_real_sales,
    analyze_monthly_real_sales_by_year,
)
from data_loader import load_sales_data
from event_analysis import (
    analyze_events,
    compare_event_vs_regular_days,
    compare_holiday_vs_regular_days,
    compare_day_categories,
    compare_nonholiday_events,
)

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
CALENDAR_FILE = BASE_DIR / "data" / "calendar" / "calendar_all_years.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

WEEKDAY_NAMES = {
    0: "Saturday",
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
}
MONTH_NAMES = {
    1: "Farvardin",
    2: "Ordibehesht",
    3: "Khordad",
    4: "Tir",
    5: "Mordad",
    6: "Shahrivar",
    7: "Mehr",
    8: "Aban",
    9: "Azar",
    10: "Dey",
    11: "Bahman",
    12: "Esfand",
}


def print_section(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


def save_csv(dataframe, filename, index=True):
    path = OUTPUT_DIR / filename
    dataframe.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"Saved: {path.name}")


def save_current_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved chart: {filename}")


def normalize_jalali_date(value):
    text = str(value).strip().replace("-", "/")
    parts = text.split("/")
    if len(parts) == 3 and all(part.strip().isdigit() for part in parts):
        return f"{int(parts[0]):04d}/{int(parts[1]):02d}/{int(parts[2]):02d}"
    return text


def jalali_sort(df):
    return df.sort_values(["year", "month", "day"]).reset_index(drop=True)


# ============================================================
# DATA LOADING / VALIDATION
# ============================================================
def load_calendar_data():
    if not CALENDAR_FILE.exists():
        raise FileNotFoundError(f"Calendar file not found: {CALENDAR_FILE}")
    calendar = pd.read_csv(CALENDAR_FILE, encoding="utf-8-sig")
    required = {"date", "title_fa", "is_holiday"}
    missing = required - set(calendar.columns)
    if missing:
        raise ValueError(f"Calendar file is missing columns: {sorted(missing)}")

    calendar["date"] = calendar["date"].map(normalize_jalali_date)
    holiday_raw = calendar["is_holiday"].astype("string").str.strip().str.lower()
    holiday_map = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }
    parsed = holiday_raw.map(holiday_map)
    if parsed.isna().any():
        examples = holiday_raw[parsed.isna()].drop_duplicates().head(10).tolist()
        raise ValueError(
            "Calendar contains missing/unknown is_holiday values. "
            f"Examples: {examples}. Fix the calendar instead of silently treating them as non-holidays."
        )
    calendar["is_holiday"] = parsed.astype(bool)
    if calendar["date"].isna().any() or calendar["date"].eq("").any():
        raise ValueError("Calendar contains empty dates.")
    return calendar


def prepare_data():
    # ========================================================
    # LOAD SOURCE DATA
    # ========================================================

    sales = load_sales_data()
    cpi = load_cpi_data()

    sales = add_real_sales(sales, cpi)

    calendar = load_calendar_data()

    # ========================================================
    # NORMALIZE AND VALIDATE SALES DATES
    # ========================================================

    sales["jalali_date"] = sales["jalali_date"].map(normalize_jalali_date)

    if sales["jalali_date"].isna().any():
        raise ValueError("Sales data contains missing Jalali dates.")

    duplicate_sales_dates = int(
        sales.duplicated(subset=["jalali_date"], keep=False).sum()
    )

    if duplicate_sales_dates:
        raise ValueError(
            f"Sales data has {duplicate_sales_dates} "
            "rows with duplicate Jalali dates."
        )

    # ========================================================
    # NORMALIZE AND VALIDATE CALENDAR
    # ========================================================

    calendar["date"] = calendar["date"].map(normalize_jalali_date)

    if calendar["date"].isna().any() or calendar["date"].eq("").any():
        raise ValueError("Calendar contains missing or empty dates.")

    if calendar["title_fa"].isna().any():
        raise ValueError("Calendar contains events without Persian titles.")

    # Multiple events on one date are allowed.
    # Therefore, calendar dates are aggregated before merging.

    daily_calendar = calendar.groupby("date", as_index=False).agg(
        event_count=("title_fa", "count"),
        event_titles=("title_fa", lambda s: " | ".join(s.astype(str))),
        has_holiday=("is_holiday", "max"),
        has_nonholiday_event=("is_holiday", lambda s: (~s).any()),
    )

    # ========================================================
    # MERGE SALES AND CALENDAR
    # ========================================================

    merged = sales.merge(
        daily_calendar,
        left_on="jalali_date",
        right_on="date",
        how="left",
        validate="one_to_one",
        indicator="_calendar_merge",
    )

    unmatched = int(merged["_calendar_merge"].eq("left_only").sum())

    matched = int(merged["_calendar_merge"].eq("both").sum())

    merged = merged.drop(columns=["_calendar_merge"])

    # ========================================================
    # FILL DAYS WITHOUT EVENTS
    # ========================================================

    merged["event_count"] = merged["event_count"].fillna(0).astype(int)

    merged["event_titles"] = merged["event_titles"].fillna("No event")

    merged["has_holiday"] = merged["has_holiday"].fillna(False).astype(bool)

    merged["has_nonholiday_event"] = (
        merged["has_nonholiday_event"].fillna(False).astype(bool)
    )

    merged["has_event"] = merged["event_count"] > 0

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    if len(merged) != len(sales):
        raise ValueError(
            "Calendar merge changed the number of sales rows. "
            f"Before: {len(sales)}, After: {len(merged)}"
        )

    if merged["jalali_date"].duplicated().any():
        raise ValueError("Duplicate Jalali dates detected after calendar merge.")

    # ========================================================
    # REPORT
    # ========================================================

    print_section("DATA LOADING / CALENDAR VALIDATION")

    print(f"Sales rows: {len(sales):,}")
    print(f"Calendar event records: {len(calendar):,}")
    print(f"Unique calendar dates: " f"{calendar['date'].nunique():,}")

    print(f"Matched sales dates: {matched:,}")
    print(f"Sales dates without events: {unmatched:,}")

    print(f"Days with events: " f"{merged['has_event'].sum():,}")

    print(f"Days with holidays: " f"{merged['has_holiday'].sum():,}")

    print(f"Days with non-holiday events: " f"{merged['has_nonholiday_event'].sum():,}")

    print(f"Days with multiple events: " f"{(merged['event_count'] > 1).sum():,}")

    print(
        f"Duplicate sales dates after merge: "
        f"{merged['jalali_date'].duplicated().sum():,}"
    )

    if unmatched:
        print(
            "INFO: These sales dates have no registered "
            "calendar event. They are treated as regular "
            "calendar days, not as missing sales data."
        )

    print("Calendar merge validation: PASSED")

    return jalali_sort(merged), calendar


# ============================================================
# GENERAL ANALYSES
# ============================================================
def run_event_analysis(df, calendar):
    print_section("EVENT SALES ANALYSIS")
    result = analyze_events(df, calendar)
    if result is not None and not result.empty:
        print(result.round(2).to_string(index=False))
        save_csv(result, "event_sales_analysis.csv", index=False)


def run_holiday_analysis(df):
    valid = df.dropna(subset=["sales_thousand_toman"]).copy()
    print_section("HOLIDAY VS NON-HOLIDAY SALES")
    overall = (
        valid.groupby("has_holiday")["sales_thousand_toman"]
        .agg(
            average_sales="mean",
            median_sales="median",
            total_sales="sum",
            recorded_days="count",
        )
        .reindex([False, True])
    )
    overall.index = ["Non-Holiday", "Holiday"]
    print(overall.round(2).to_string())
    save_csv(overall, "nominal_holiday_comparison.csv")


def run_inflation_analysis(df):
    print_section("YEARLY NOMINAL VS REAL SALES")
    result = analyze_yearly_real_sales(df)
    print(result.round(2).to_string())
    save_csv(result, "yearly_nominal_vs_real_sales.csv")


def run_real_sales_summaries(df):
    print_section("YEARLY AVERAGE DAILY REAL SALES")
    result = analyze_yearly_average_real_sales(df)
    print(result.round(2).to_string())
    save_csv(result, "yearly_average_daily_real_sales.csv")

    for label, func, filename in [
        ("WEEKDAY REAL SALES", analyze_weekday_real_sales, "weekday_real_sales.csv"),
        (
            "WEEKDAY REAL SALES BY YEAR",
            analyze_weekday_real_sales_by_year,
            "weekday_real_sales_by_year.csv",
        ),
        ("MONTHLY REAL SALES", analyze_monthly_real_sales, "monthly_real_sales.csv"),
        (
            "MONTHLY REAL SALES BY YEAR",
            analyze_monthly_real_sales_by_year,
            "monthly_real_sales_by_year.csv",
        ),
    ]:
        print_section(label)
        table = func(df)
        print(table.round(2).to_string())
        save_csv(table, filename)


def run_nowruz_analysis(df):
    data = df.dropna(subset=["sales_thousand_toman"]).copy()
    data["is_nowruz"] = (
        data["event_titles"]
        .astype(str)
        .str.contains("ظ†ظˆط±ظˆط²|ط³غŒط²ط¯ظ‡â€Œط¨ظ‡â€Œط¯ط±", regex=True, na=False)
    )
    result = data.groupby("is_nowruz")["sales_thousand_toman"].agg(
        ["count", "mean", "median", "sum"]
    )
    print_section("NOWRUZ VS OTHER DAYS")
    print(result.to_string())
    save_csv(result, "nowruz_sales_comparison.csv")


def run_data_quality_analysis(df):
    print_section("FINAL DATA QUALITY SUMMARY")
    quality = df.groupby("year").agg(
        total_days=("sales_thousand_toman", "size"),
        recorded_days=("sales_thousand_toman", "count"),
        missing_days=("sales_thousand_toman", lambda s: s.isna().sum()),
        zero_sales_days=("sales_thousand_toman", lambda s: s.eq(0).sum()),
        positive_sales_days=("sales_thousand_toman", lambda s: s.gt(0).sum()),
        total_sales=("sales_thousand_toman", "sum"),
    )
    quality["missing_percentage"] = (
        quality["missing_days"] / quality["total_days"] * 100
    )
    quality["zero_sales_percentage"] = (
        quality["zero_sales_days"] / quality["recorded_days"].replace(0, np.nan) * 100
    )
    print(quality.round(2).to_string())
    save_csv(quality, "data_quality_summary.csv")

    monthly = df.groupby(["year", "month"]).agg(
        calendar_days=("day", "size"),
        recorded_days=("sales_thousand_toman", "count"),
    )
    monthly["missing_days"] = monthly["calendar_days"] - monthly["recorded_days"]
    monthly["coverage_pct"] = monthly["recorded_days"] / monthly["calendar_days"] * 100
    save_csv(monthly, "monthly_data_coverage.csv")
    return quality, monthly


def run_yearly_analysis(df):
    print_section("YEARLY SALES ANALYSIS - NOMINAL AND REAL")
    yearly = df.groupby("year").agg(
        nominal_average_daily_sales=("sales_thousand_toman", "mean"),
        nominal_total_sales=("sales_thousand_toman", "sum"),
        real_average_daily_sales=("real_sales_thousand_toman", "mean"),
        real_total_sales=("real_sales_thousand_toman", "sum"),
        recorded_days=("sales_thousand_toman", "count"),
        real_recorded_days=("real_sales_thousand_toman", "count"),
    )
    yearly["calendar_days"] = df.groupby("year").size()
    yearly["sales_coverage_pct"] = (
        yearly["recorded_days"] / yearly["calendar_days"] * 100
    )
    nominal_growth = yearly["nominal_average_daily_sales"].pct_change() * 100
    real_growth = yearly["real_average_daily_sales"].pct_change() * 100
    comparable = yearly["sales_coverage_pct"].ge(95) & yearly[
        "sales_coverage_pct"
    ].shift(1).ge(95)
    yearly["nominal_average_growth_pct"] = nominal_growth.where(comparable)
    yearly["real_average_growth_pct"] = real_growth.where(comparable)
    print(
        "Annual growth is suppressed when either year has less than 95% sales coverage."
    )
    print(yearly.round(2).to_string())
    save_csv(yearly, "yearly_nominal_real_growth.csv")

    # The 1402/1403 comparison is restricted to the same Jalali calendar window.
    same = df[
        df["year"].isin([1402, 1403])
        & ((df["month"] < 11) | ((df["month"] == 11) & (df["day"] <= 15)))
    ].copy()
    paired = same.pivot_table(
        index=["month", "day"],
        columns="year",
        values=["sales_thousand_toman", "real_sales_thousand_toman"],
        aggfunc="first",
    )
    # Keep only dates with an observed sale in both years.
    if not paired.empty:
        for metric in ["sales_thousand_toman", "real_sales_thousand_toman"]:
            cols = [(metric, 1402), (metric, 1403)]
            if all(c in paired.columns for c in cols):
                matched = paired[cols].dropna()
                totals = matched.sum()
                averages = matched.mean()
                growth = (
                    (averages.iloc[1] / averages.iloc[0] - 1) * 100
                    if averages.iloc[0]
                    else np.nan
                )
                print_section(f"MATCHED SAME-PERIOD COMPARISON: {metric}")
                print(
                    pd.DataFrame(
                        {"total_sales": totals, "average_daily_sales": averages}
                    )
                    .round(2)
                    .to_string()
                )
                print(
                    f"Matched calendar days: {len(matched)} | Average daily growth: {growth:.2f}%"
                )

    monthly = (
        same.groupby(["month", "year"])
        .agg(
            nominal_sales=("sales_thousand_toman", "sum"),
            real_sales=("real_sales_thousand_toman", "sum"),
            nominal_days=("sales_thousand_toman", "count"),
            real_days=("real_sales_thousand_toman", "count"),
        )
        .reset_index()
    )
    save_csv(monthly, "same_period_monthly_nominal_real_1402_1403.csv", index=False)


def run_monthly_analysis(df, coverage):
    print_section("MONTHLY PERFORMANCE - COMPLETE MONTHS ONLY")
    complete_keys = coverage.index[coverage["coverage_pct"].ge(100)]
    key_index = pd.MultiIndex.from_frame(df[["year", "month"]])
    complete = df.loc[key_index.isin(complete_keys)].copy()
    summary = (
        complete.groupby("month")
        .agg(
            average_daily_sales=("sales_thousand_toman", "mean"),
            total_sales=("sales_thousand_toman", "sum"),
            recorded_days=("sales_thousand_toman", "count"),
            years_available=("year", "nunique"),
        )
        .sort_values("average_daily_sales", ascending=False)
    )
    print(summary.round(2).to_string())
    save_csv(summary, "complete_monthly_performance.csv")

    monthly_by_year = complete.pivot_table(
        index="month", columns="year", values="sales_thousand_toman", aggfunc="mean"
    )
    save_csv(monthly_by_year, "monthly_sales_by_year.csv")
    ranks = monthly_by_year.rank(axis=0, ascending=False, method="min")
    save_csv(ranks, "monthly_rank_by_year.csv")
    rank_summary = pd.DataFrame(
        {
            "average_rank": ranks.mean(axis=1),
            "years_available": ranks.count(axis=1),
            "top_3_years": (ranks <= 3).sum(axis=1),
        }
    )
    rank_summary["top_3_percentage"] = (
        rank_summary["top_3_years"] / rank_summary["years_available"] * 100
    )
    print_section("MONTHLY RANK STABILITY")
    print(rank_summary.sort_values("average_rank").round(2).to_string())
    save_csv(rank_summary, "monthly_performance_stability.csv")


def run_seasonality_analysis(df, coverage):
    # Partial months are excluded from seasonality estimates.
    complete_keys = coverage.index[coverage["coverage_pct"].ge(100)]
    row_keys = pd.MultiIndex.from_frame(df[["year", "month"]])
    complete = df.loc[row_keys.isin(complete_keys)].copy()
    month_year = (
        complete.groupby(["year", "month"])["real_sales_thousand_toman"]
        .mean()
        .rename("average_real_sales")
        .reset_index()
    )
    seasonality = (
        month_year.groupby("month")["average_real_sales"]
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=False)
    )
    overall = month_year.groupby("year")["average_real_sales"].transform("mean")
    month_year["seasonality_index"] = month_year["average_real_sales"] / overall * 100
    index = (
        month_year.groupby("month")["seasonality_index"]
        .mean()
        .sort_values(ascending=False)
    )
    print_section("REAL MONTHLY SEASONALITY - COMPLETE MONTHS")
    print(seasonality.round(2).to_string())
    print_section("REAL SEASONALITY INDEX")
    print(index.round(2).to_string())
    save_csv(seasonality, "real_monthly_seasonality_complete_months.csv")
    save_csv(index.to_frame("seasonality_index"), "real_seasonality_index.csv")
    index.sort_index().plot(kind="bar", figsize=(10, 5))
    plt.title("Real Monthly Seasonality Index (Complete Months)")
    plt.xlabel("Jalali month")
    plt.ylabel("Index (year average = 100)")
    plt.grid(axis="y", alpha=0.25)
    save_current_plot("real_seasonality_index.png")


def run_special_month_analysis(df):
    for month, label in [(12, "ESFAND"), (6, "SHAHRIVAR")]:
        data = df[df["month"].eq(month) & df["sales_thousand_toman"].notna()].copy()
        if data.empty:
            continue
        daily = data.groupby("day")["sales_thousand_toman"].agg(
            ["mean", "median", "count"]
        )
        print_section(f"{label} DAILY SALES PATTERN")
        print(daily.round(2).to_string())
        save_csv(daily, f"{label.lower()}_daily_sales_pattern.csv")
        data["period"] = np.where(data["day"].le(15), "First Half", "Second Half")
        period = data.groupby("period")["sales_thousand_toman"].agg(
            ["mean", "median", "count"]
        )
        print_section(f"{label} FIRST HALF VS SECOND HALF")
        print(period.round(2).to_string())
        save_csv(period, f"{label.lower()}_period_comparison.csv")
        period["mean"].plot(kind="bar", figsize=(7, 4))
        plt.title(f"{label}: First Half vs Second Half")
        plt.ylabel("Average daily sales (thousand toman)")
        plt.grid(axis="y", alpha=0.25)
        save_current_plot(f"{label.lower()}_period_comparison.png")
        if month == 6:
            top_days = data.nlargest(10, "sales_thousand_toman")[
                ["year", "day", "sales_thousand_toman"]
            ]
            save_csv(top_days, "top_10_shahrivar_sales_days.csv", index=False)
            data["daily_share_pct"] = (
                data["sales_thousand_toman"]
                / data.groupby("year")["sales_thousand_toman"].transform("sum")
                * 100
            )
            share = (
                data.groupby("day")["daily_share_pct"]
                .agg(["mean", "median", "std", "count"])
                .sort_values("median", ascending=False)
            )
            save_csv(share, "shahrivar_daily_sales_share.csv")


def run_weekday_analysis(df):
    valid = df.dropna(subset=["sales_thousand_toman"])
    weekday = valid.groupby("weekday")["sales_thousand_toman"].agg(
        average_sales="mean",
        median_sales="median",
        total_sales="sum",
        recorded_days="count",
    )
    weekday.index = weekday.index.map(WEEKDAY_NAMES)
    weekday = weekday.sort_values("average_sales", ascending=False)
    print_section("WEEKDAY SALES ANALYSIS")
    print(weekday.round(2).to_string())
    save_csv(weekday, "weekday_sales_summary.csv")

    by_year = (
        valid.groupby(["year", "weekday"])["sales_thousand_toman"].mean().unstack()
    )
    by_year.columns = [WEEKDAY_NAMES.get(c, str(c)) for c in by_year.columns]
    save_csv(by_year, "weekday_sales_by_year_pivot.csv")
    rank = by_year.rank(axis=1, ascending=False, method="min")
    save_csv(rank, "weekday_rank_by_year.csv")
    stability = pd.DataFrame(
        {
            "average_rank": rank.mean(axis=0),
            "years_available": rank.count(axis=0),
            "top_3_years": rank.le(3).sum(axis=0),
        }
    )
    stability["top_3_percentage"] = (
        stability["top_3_years"] / stability["years_available"] * 100
    )
    stability = stability.sort_values("average_rank")
    print_section("WEEKDAY PERFORMANCE STABILITY")
    print(stability.round(2).to_string())
    save_csv(stability, "weekday_performance_stability.csv")


def run_outlier_analysis(df):
    print_section("YEARLY HIGH SALES OUTLIERS")
    records = []
    for year, group in df.groupby("year"):
        sales = group["sales_thousand_toman"].dropna()
        if sales.empty:
            continue
        q1, q3 = sales.quantile([0.25, 0.75])
        upper = q3 + 1.5 * (q3 - q1)
        outliers = group[group["sales_thousand_toman"].gt(upper)].copy()
        outliers["upper_bound"] = upper
        records.append(outliers)
        print(f"Year {year}: upper={upper:.2f}, high outliers={len(outliers)}")
    if records:
        result = pd.concat(records, ignore_index=True)
        save_csv(result, "yearly_outliers.csv", index=False)


def run_sales_trend_analysis(df):
    # Keep all calendar rows: rolling(30) now means 30 calendar rows, not 30 recorded-sales rows.
    daily = jalali_sort(df).copy().reset_index(drop=True)
    daily["calendar_day_index"] = np.arange(len(daily))
    daily["moving_average_30_calendar_days"] = (
        daily["sales_thousand_toman"].rolling(30, min_periods=10).mean()
    )
    plt.figure(figsize=(14, 5))
    plt.plot(
        daily["calendar_day_index"],
        daily["sales_thousand_toman"],
        alpha=0.25,
        linewidth=0.7,
        label="Daily nominal sales",
    )
    plt.plot(
        daily["calendar_day_index"],
        daily["moving_average_30_calendar_days"],
        linewidth=2,
        label="30-calendar-row moving average",
    )
    plt.title("Daily Sales and 30-Calendar-Day Moving Average")
    plt.xlabel("Calendar day index (all dates retained)")
    plt.ylabel("Sales (thousand toman)")
    plt.legend()
    plt.grid(True, alpha=0.2)
    save_current_plot("daily_sales_trend_calendar_days.png")
    save_csv(
        daily[
            [
                "year",
                "month",
                "day",
                "sales_thousand_toman",
                "moving_average_30_calendar_days",
            ]
        ],
        "daily_sales_trend.csv",
        index=False,
    )


# ============================================================
# REGRESSION + MACHINE LEARNING + FORECASTING
# ============================================================
def run_regression_and_ml(merged, calendar):
    model_df = merged.dropna(subset=["real_sales_thousand_toman"]).copy()
    model_df = model_df[model_df["real_sales_thousand_toman"].ge(0)].copy()
    model_df["log_real_sales"] = np.log1p(model_df["real_sales_thousand_toman"])

    print_section("HOLIDAY REGRESSION - CONTROLLED MODEL")
    model = smf.ols(
        "log_real_sales ~ has_holiday + C(month) + C(weekday) + C(year)", data=model_df
    ).fit(cov_type="HC3")
    print(model.summary())
    save_csv(
        pd.DataFrame(
            {
                "term": model.params.index,
                "coefficient": model.params.values,
                "p_value": model.pvalues.values,
            }
        ),
        "holiday_regression_coefficients.csv",
        index=False,
    )

    holiday_comparison = model_df.groupby("has_holiday")[
        "real_sales_thousand_toman"
    ].agg(["count", "mean", "median", "std"])
    save_csv(holiday_comparison, "holiday_real_sales_comparison.csv")
    holiday_by_month = model_df.groupby(["month", "has_holiday"])[
        "real_sales_thousand_toman"
    ].agg(["count", "mean", "median"])
    save_csv(holiday_by_month, "holiday_real_sales_by_month.csv")

    print_section("HOLIDAY REGRESSION - MONTH INTERACTIONS")
    model_2 = smf.ols(
        "log_real_sales ~ has_holiday * C(month) + C(weekday) + C(year)", data=model_df
    ).fit(cov_type="HC3")
    print(model_2.summary())
    effects, p_values = [], []
    base = "has_holiday[T.True]"
    for month in range(1, 13):
        hypothesis = (
            f"{base} = 0"
            if month == 1
            else f"{base} + has_holiday[T.True]:C(month)[T.{month}] = 0"
        )
        test = model_2.t_test(hypothesis)
        beta, p = float(test.effect.item()), float(test.pvalue)
        effects.append((month, beta, 100 * (np.exp(beta) - 1), p))
        p_values.append(p)
    _, adjusted, _, _ = multipletests(p_values, method="bonferroni")
    effect_table = pd.DataFrame(
        effects,
        columns=["month", "holiday_log_effect", "holiday_effect_pct", "p_value"],
    )
    effect_table["bonferroni_adjusted_p"] = adjusted
    print(effect_table.round(4).to_string(index=False))
    save_csv(effect_table, "adjusted_monthly_holiday_effects.csv", index=False)

    # All sales-history features are calculated on the complete daily calendar before dropping missing targets.
    print_section("FEATURE ENGINEERING")
    ml_df = jalali_sort(merged).copy()
    target = "real_sales_thousand_toman"
    history = ml_df[target].shift(1)
    for lag in [1, 2, 7, 14, 30]:
        ml_df[f"lag_{lag}"] = ml_df[target].shift(lag)
    for window in [7, 14, 30]:
        rolling = history.rolling(window=window, min_periods=window)
        ml_df[f"rolling_mean_{window}"] = rolling.mean()
        ml_df[f"rolling_median_{window}"] = rolling.median()
        ml_df[f"rolling_std_{window}"] = rolling.std()
    ml_df["rolling_max_7"] = history.rolling(7, min_periods=7).max()
    ml_df["rolling_min_7"] = history.rolling(7, min_periods=7).min()
    ml_df["sales_momentum_7"] = ml_df["lag_1"] / ml_df["rolling_mean_7"].replace(
        0, np.nan
    )
    ml_df["sales_change_7"] = ml_df["lag_1"] - ml_df["lag_7"]
    ml_df["month_sin"] = np.sin(2 * np.pi * (ml_df["month"] - 1) / 12)
    ml_df["month_cos"] = np.cos(2 * np.pi * (ml_df["month"] - 1) / 12)
    ml_df["weekday_sin"] = np.sin(2 * np.pi * ml_df["weekday"] / 7)
    ml_df["weekday_cos"] = np.cos(2 * np.pi * ml_df["weekday"] / 7)
    ml_df["day_sin"] = np.sin(2 * np.pi * (ml_df["day"] - 1) / 31)
    ml_df["day_cos"] = np.cos(2 * np.pi * (ml_df["day"] - 1) / 31)
    ml_df["day_of_year_approx"] = (ml_df["month"] - 1) * 30 + ml_df["day"]
    ml_df["day_of_year_sin"] = np.sin(2 * np.pi * ml_df["day_of_year_approx"] / 365)
    ml_df["day_of_year_cos"] = np.cos(2 * np.pi * ml_df["day_of_year_approx"] / 365)
    ml_df["is_month_start"] = ml_df["day"].le(3).astype(int)
    ml_df["is_month_end"] = ml_df["day"].ge(27).astype(int)
    ml_df["is_weekend"] = ml_df["weekday"].isin([5, 6]).astype(int)

    features = [
        "year",
        "month",
        "day",
        "weekday",
        "has_holiday",
        "has_nonholiday_event",
        "event_count",
        "is_weekend",
        "is_month_start",
        "is_month_end",
        "month_sin",
        "month_cos",
        "weekday_sin",
        "weekday_cos",
        "day_sin",
        "day_cos",
        "day_of_year_sin",
        "day_of_year_cos",
        "lag_1",
        "lag_2",
        "lag_7",
        "lag_14",
        "lag_30",
        "rolling_mean_7",
        "rolling_median_7",
        "rolling_std_7",
        "rolling_mean_14",
        "rolling_median_14",
        "rolling_std_14",
        "rolling_mean_30",
        "rolling_median_30",
        "rolling_std_30",
        "rolling_max_7",
        "rolling_min_7",
        "sales_momentum_7",
        "sales_change_7",
    ]
    ml_df[["has_holiday", "has_nonholiday_event"]] = ml_df[
        ["has_holiday", "has_nonholiday_event"]
    ].astype(int)
    ml_df[features] = ml_df[features].replace([np.inf, -np.inf], np.nan)
    ml_data = ml_df.dropna(subset=features + [target]).copy()
    ml_data = ml_data[ml_data[target].ge(0)].reset_index(drop=True)
    if len(ml_data) < 300:
        raise ValueError(
            f"Only {len(ml_data)} rows are available for ML; check data coverage and feature gaps."
        )
    save_csv(
        pd.DataFrame({"feature": features}), "engineered_feature_list.csv", index=False
    )
    print(
        f"Original rows: {len(merged)} | ML rows: {len(ml_data)} | Features: {len(features)}"
    )

    # Chronological split; test is not used for selection.
    n = len(ml_data)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    train, val, test = (
        ml_data.iloc[:train_end].copy(),
        ml_data.iloc[train_end:val_end].copy(),
        ml_data.iloc[val_end:].copy(),
    )
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Chronological split produced an empty partition.")
    X_train, y_train = train[features], train[target]
    X_val, y_val = val[features], val[target]
    X_test, y_test = test[features], test[target]
    train_val = pd.concat([train, val], ignore_index=True)
    X_train_final, y_train_final = train_val[features], train_val[target]
    print_section("CHRONOLOGICAL SPLIT")
    for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
        print(
            f"{name}: {len(part)} rows | {part.iloc[0]['year']}-{part.iloc[0]['month']:02.0f}-{part.iloc[0]['day']:02.0f}"
            f" to {part.iloc[-1]['year']}-{part.iloc[-1]['month']:02.0f}-{part.iloc[-1]['day']:02.0f}"
        )

    candidates = []
    for depth, leaf, trees in [(8, 6, 300), (12, 4, 400), (None, 8, 400)]:
        candidates.append(
            (
                f"RandomForest_d{depth}_l{leaf}",
                RandomForestRegressor(
                    n_estimators=trees,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    min_samples_split=max(2, leaf * 2),
                    max_features=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        )
    for depth, leaf, trees in [(10, 5, 300), (None, 4, 400)]:
        candidates.append(
            (
                f"ExtraTrees_d{depth}_l{leaf}",
                ExtraTreesRegressor(
                    n_estimators=trees,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    min_samples_split=max(2, leaf * 2),
                    max_features=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        )
    for rate, leaves, iterations in [(0.05, 15, 250), (0.04, 20, 350)]:
        candidates.append(
            (
                f"HistGradientBoosting_lr{rate}_leaf{leaves}",
                HistGradientBoostingRegressor(
                    learning_rate=rate,
                    max_iter=iterations,
                    max_leaf_nodes=leaves,
                    l2_regularization=2.0,
                    min_samples_leaf=25,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    for rate, depth, estimators, leaf in [(0.03, 2, 300, 8), (0.02, 2, 450, 10)]:
        candidates.append(
            (
                f"GradientBoosting_lr{rate}_d{depth}",
                GradientBoostingRegressor(
                    learning_rate=rate,
                    max_depth=depth,
                    n_estimators=estimators,
                    min_samples_leaf=leaf,
                    loss="huber",
                    random_state=RANDOM_STATE,
                ),
            )
        )
    for alpha in [10.0, 100.0]:
        candidates.append(
            (f"Ridge_alpha{alpha}", make_pipeline(StandardScaler(), Ridge(alpha=alpha)))
        )

    def metrics(name, actual, predicted, split):
        actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
        return {
            "model": name,
            "split": split,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": r2_score(actual, predicted),
            "Bias_pred_minus_actual": float(np.mean(predicted - actual)),
            "WAPE_pct": float(
                np.abs(predicted - actual).sum() / max(np.abs(actual).sum(), 1e-9) * 100
            ),
        }

    print_section("MODEL TUNING ON VALIDATION")
    validation_rows, best_by_family = [], {}
    for name, estimator in candidates:
        estimator.fit(X_train, y_train)
        pred = np.maximum(estimator.predict(X_val), 0)
        row = metrics(name, y_val, pred, "Validation")
        validation_rows.append(row)
        family = name.split("_")[0]
        if (
            family not in best_by_family
            or row["MAE"] < best_by_family[family]["validation_mae"]
        ):
            best_by_family[family] = {
                "name": name,
                "estimator": estimator,
                "validation_mae": row["MAE"],
                "validation_pred": pred,
            }
        print(
            f"{name:40s} | MAE {row['MAE']:9.2f} | RMSE {row['RMSE']:9.2f} | R2 {row['R2']:.4f}"
        )

    baseline_val = np.maximum(val["rolling_mean_7"].to_numpy(), 0)
    baseline_row = metrics("Baseline_RollingMean7", y_val, baseline_val, "Validation")
    validation_rows.append(baseline_row)
    validation_table = pd.DataFrame(validation_rows).sort_values("MAE")
    print("\nValidation ranking:")
    print(validation_table.round(3).to_string(index=False))
    save_csv(validation_table, "model_validation_comparison.csv", index=False)

    # Refit each ML family on train+validation, and keep a baseline prediction for comparison.
    final_models, test_rows = {}, []
    predictions = pd.DataFrame(
        {
            "year": test.year.to_numpy(),
            "month": test.month.to_numpy(),
            "day": test.day.to_numpy(),
            "actual_sales": y_test.to_numpy(),
        }
    )
    for family, item in best_by_family.items():
        fitted = clone(item["estimator"])
        fitted.fit(X_train_final, y_train_final)
        pred = np.maximum(fitted.predict(X_test), 0)
        final_models[family] = fitted
        predictions[f"pred_{family}"] = pred
        test_rows.append(metrics(family, y_test, pred, "Test"))
    baseline_test = np.maximum(test["rolling_mean_7"].to_numpy(), 0)
    predictions["pred_Baseline_RollingMean7"] = baseline_test
    test_rows.append(metrics("Baseline_RollingMean7", y_test, baseline_test, "Test"))
    test_table = pd.DataFrame(test_rows).sort_values("MAE")
    print_section("HELD-OUT TEST COMPARISON")
    print(test_table.round(3).to_string(index=False))
    save_csv(test_table, "model_test_comparison.csv", index=False)
    save_csv(predictions, "all_model_test_predictions.csv", index=False)

    # IMPORTANT FIX: the baseline participates in model selection too.
    best_ml_family = min(
        best_by_family, key=lambda f: best_by_family[f]["validation_mae"]
    )
    best_ml_mae = best_by_family[best_ml_family]["validation_mae"]
    if baseline_row["MAE"] <= best_ml_mae:
        selected_family = "Baseline_RollingMean7"
        selected_name = selected_family
        selected_model = None
        selected_test_predictions = baseline_test
        selected_validation_predictions = baseline_val
        selected_validation_model = None
    else:
        selected_family = best_ml_family
        selected_name = best_by_family[selected_family]["name"]
        selected_model = final_models[selected_family]
        selected_test_predictions = predictions[f"pred_{selected_family}"].to_numpy()
        selected_validation_predictions = best_by_family[selected_family][
            "validation_pred"
        ]
        selected_validation_model = best_by_family[selected_family]["estimator"]
    print(f"\nSelected by validation MAE (baseline included): {selected_name}")

    if selected_model is not None:
        if hasattr(selected_model, "feature_importances_"):
            imp_values, imp_method = (
                selected_model.feature_importances_,
                "tree_impurity",
            )
        elif (
            hasattr(selected_model, "named_steps")
            and "ridge" in selected_model.named_steps
        ):
            imp_values, imp_method = (
                np.abs(selected_model.named_steps["ridge"].coef_),
                "absolute_standardized_coefficient",
            )
        else:
            imp_values, imp_method = np.zeros(len(features)), "not_available"
        importance = pd.DataFrame(
            {"feature": features, "importance": imp_values, "method": imp_method}
        ).sort_values("importance", ascending=False)
        print_section("FEATURE IMPORTANCE")
        print(importance.head(25).round(5).to_string(index=False))
        save_csv(importance, "best_model_feature_importance.csv", index=False)
        try:
            perm = permutation_importance(
                selected_validation_model,
                X_val,
                y_val,
                n_repeats=8,
                random_state=RANDOM_STATE,
                scoring="neg_mean_absolute_error",
                n_jobs=-1,
            )
            perm_df = pd.DataFrame(
                {
                    "feature": features,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            ).sort_values("importance_mean", ascending=False)
            save_csv(perm_df, "validation_permutation_importance.csv", index=False)
        except Exception as exc:
            print("Permutation importance warning:", repr(exc))
    else:
        print("Baseline selected: feature importance is not applicable.")

    test_results = test[
        [
            "year",
            "month",
            "day",
            "weekday",
            "has_holiday",
            "has_nonholiday_event",
            "event_count",
        ]
    ].copy()
    if "jalali_date" in test.columns:
        test_results["jalali_date"] = test["jalali_date"].to_numpy()
    if "event_titles" in test.columns:
        test_results["event_titles"] = test["event_titles"].to_numpy()
    test_results["actual_sales"] = y_test.to_numpy()
    test_results["predicted_sales"] = selected_test_predictions
    test_results["error_pred_minus_actual"] = (
        selected_test_predictions - y_test.to_numpy()
    )
    test_results["absolute_error"] = np.abs(test_results["error_pred_minus_actual"])
    test_results["absolute_error_pct"] = (
        test_results["absolute_error"]
        / test_results["actual_sales"].replace(0, np.nan)
        * 100
    )
    test_results["direction"] = np.select(
        [
            test_results["error_pred_minus_actual"].gt(0),
            test_results["error_pred_minus_actual"].lt(0),
        ],
        ["Overprediction", "Underprediction"],
        default="Exact",
    )
    selected_metrics = pd.DataFrame(
        [metrics(selected_name, y_test, selected_test_predictions, "Test")]
    )
    print_section("SELECTED MODEL TEST METRICS")
    print(selected_metrics.round(3).to_string(index=False))
    print(
        "Median absolute error:",
        round(float(test_results["absolute_error"].median()), 2),
    )
    print(
        "90th percentile absolute error:",
        round(float(test_results["absolute_error"].quantile(0.90)), 2),
    )
    print("MAPE is not used because zero and near-zero sales make it unstable.")
    save_csv(selected_metrics, "selected_model_test_metrics.csv", index=False)
    save_csv(test_results, "best_model_test_predictions_and_errors.csv", index=False)
    save_csv(
        test_results.nlargest(20, "absolute_error"),
        "top_20_prediction_errors.csv",
        index=False,
    )

    def grouped_errors(column, filename):
        table = (
            test_results.groupby(column, dropna=False, observed=False)
            .agg(
                recorded_days=("actual_sales", "size"),
                average_actual_sales=("actual_sales", "mean"),
                average_predicted_sales=("predicted_sales", "mean"),
                MAE=("absolute_error", "mean"),
                median_absolute_error=("absolute_error", "median"),
                mean_bias=("error_pred_minus_actual", "mean"),
            )
            .reset_index()
        )
        save_csv(table, filename, index=False)
        return table

    for col, file in [
        ("month", "best_model_errors_by_month.csv"),
        ("weekday", "best_model_errors_by_weekday.csv"),
        ("has_holiday", "best_model_errors_by_holiday.csv"),
        ("has_nonholiday_event", "best_model_errors_by_event_flag.csv"),
    ]:
        grouped_errors(col, file)

    bins = [0, 3000, 6000, 10000, 15000, np.inf]
    labels = ["0-3000", "3000-6000", "6000-10000", "10000-15000", "Above 15000"]
    test_results["sales_level"] = pd.cut(
        test_results["actual_sales"], bins=bins, labels=labels, include_lowest=True
    )
    sales_errors = grouped_errors("sales_level", "best_model_errors_by_sales_level.csv")
    save_csv(sales_errors, "best_model_errors_by_sales_level.csv", index=False)

    train_levels = (
        pd.cut(y_train_final, bins=bins, labels=labels, include_lowest=True)
        .value_counts()
        .reindex(labels)
    )
    test_levels = (
        pd.cut(y_test, bins=bins, labels=labels, include_lowest=True)
        .value_counts()
        .reindex(labels)
    )
    distribution = pd.DataFrame(
        {
            "sales_level": labels,
            "train_validation_count": train_levels.values,
            "test_count": test_levels.values,
        }
    )
    distribution["train_validation_pct"] = (
        distribution["train_validation_count"] / len(y_train_final) * 100
    )
    distribution["test_pct"] = distribution["test_count"] / len(y_test) * 100
    save_csv(distribution, "train_validation_test_sales_distribution.csv", index=False)

    # Plots
    plt.figure(figsize=(8, 6))
    plt.scatter(
        test_results["actual_sales"], test_results["predicted_sales"], alpha=0.5
    )
    maxv = float(
        max(test_results["actual_sales"].max(), test_results["predicted_sales"].max())
    )
    plt.plot([0, maxv], [0, maxv], linestyle="--")
    plt.title(f"Actual vs Predicted - {selected_name}")
    plt.xlabel("Actual real sales (thousand toman)")
    plt.ylabel("Predicted real sales (thousand toman)")
    plt.grid(alpha=0.2)
    save_current_plot("best_model_actual_vs_predicted.png")

    plt.figure(figsize=(10, 5))
    plt.hist(test_results["error_pred_minus_actual"], bins=35)
    plt.axvline(0, linestyle="--")
    plt.title("Prediction Error Distribution")
    plt.xlabel("Predicted - Actual (thousand toman)")
    plt.ylabel("Days")
    plt.grid(alpha=0.2)
    save_current_plot("best_model_error_distribution.png")

    plt.figure(figsize=(12, 5))
    plt.plot(test_results["actual_sales"].to_numpy(), label="Actual")
    plt.plot(test_results["predicted_sales"].to_numpy(), label="Predicted")
    plt.title(f"Test Timeline - {selected_name}")
    plt.ylabel("Real sales (thousand toman)")
    plt.legend()
    plt.grid(alpha=0.2)
    save_current_plot("best_model_test_timeline.png")

    # ========================================================
    # RECURSIVE 7 / 30 DAY FORECAST
    # ========================================================
    print_section("RECURSIVE 7-DAY AND 30-DAY FORECAST")
    observed = jalali_sort(merged.dropna(subset=[target])).copy()
    last_observed = observed.iloc[-1]
    origin_year, origin_month, origin_day = (
        int(last_observed.year),
        int(last_observed.month),
        int(last_observed.day),
    )
    origin_weekday = int(last_observed.weekday)
    origin_label = f"{origin_year:04d}/{origin_month:02d}/{origin_day:02d}"

    # Use the calendar's actual month lengths where available (including leap Esfand).
    month_lengths = merged.groupby(["year", "month"]).size().to_dict()
    year_lengths = merged.groupby("year").size().to_dict()

    def days_in_month(year, month):
        if (year, month) in month_lengths:
            return int(month_lengths[(year, month)])
        if month <= 6:
            return 31
        if month <= 11:
            return 30
        return 29

    # Calendar lookup gives known future holidays/events when the supplied calendar contains them.
    cal = calendar.copy()
    cal["date"] = cal["date"].map(normalize_jalali_date)
    future_calendar = cal.groupby("date").agg(
        has_holiday=("is_holiday", "max"),
        has_nonholiday_event=("is_holiday", lambda s: (~s).any()),
        event_count=("title_fa", "count"),
        event_titles=("title_fa", lambda s: " | ".join(s.astype(str))),
    )

    # Retain the final 30 calendar days, not simply the last 30 recorded sales observations.
    history_frame = jalali_sort(merged)
    history_frame = history_frame[
        (history_frame["year"] < origin_year)
        | (
            (history_frame["year"] == origin_year)
            & (history_frame["month"] < origin_month)
        )
        | (
            (history_frame["year"] == origin_year)
            & (history_frame["month"] == origin_month)
            & (history_frame["day"] <= origin_day)
        )
    ]
    hist = history_frame[target].tail(30).astype(float).to_numpy()
    if len(hist) < 30:
        raise ValueError(
            "Cannot create 30-day forecast: fewer than 30 calendar rows precede the latest recorded sale."
        )
    missing_hist = int(np.isnan(hist).sum())
    if missing_hist:
        fill_value = float(np.nanmedian(hist))
        if not np.isfinite(fill_value):
            raise ValueError(
                "Recent 30-day history has no usable sales values; forecasting stopped."
            )
        hist = np.where(np.isnan(hist), fill_value, hist)
        print(
            f"WARNING: {missing_hist} missing sales values in the last 30 calendar days were imputed with their median ({fill_value:.2f}) for recursive forecasting."
        )

    def make_future_features(
        year, month, day, weekday, holiday, nonholiday_event, event_count, sales_history
    ):
        h = np.asarray(sales_history[-30:], dtype=float)
        row = {
            "year": year,
            "month": month,
            "day": day,
            "weekday": weekday,
            "has_holiday": int(holiday),
            "has_nonholiday_event": int(nonholiday_event),
            "event_count": int(event_count),
            "is_weekend": int(weekday in [5, 6]),
            "is_month_start": int(day <= 3),
            "is_month_end": int(day >= 27),
            "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
            "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
            "weekday_sin": np.sin(2 * np.pi * weekday / 7),
            "weekday_cos": np.cos(2 * np.pi * weekday / 7),
            "day_sin": np.sin(2 * np.pi * (day - 1) / 31),
            "day_cos": np.cos(2 * np.pi * (day - 1) / 31),
        }
        doy = (month - 1) * 30 + day
        row["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365)
        row["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365)
        for lag in [1, 2, 7, 14, 30]:
            row[f"lag_{lag}"] = float(h[-lag])
        for window in [7, 14, 30]:
            recent = h[-window:]
            row[f"rolling_mean_{window}"] = float(np.mean(recent))
            row[f"rolling_median_{window}"] = float(np.median(recent))
            row[f"rolling_std_{window}"] = (
                float(np.std(recent, ddof=1)) if window > 1 else 0.0
            )
        row["rolling_max_7"] = float(np.max(h[-7:]))
        row["rolling_min_7"] = float(np.min(h[-7:]))
        row["sales_momentum_7"] = (
            row["lag_1"] / row["rolling_mean_7"] if row["rolling_mean_7"] else np.nan
        )
        row["sales_change_7"] = row["lag_1"] - row["lag_7"]
        return pd.DataFrame([[row[c] for c in features]], columns=features)

    forecast_rows = []
    fy, fm, fd, fw = origin_year, origin_month, origin_day, origin_weekday
    for step in range(1, 31):
        fd += 1
        if fd > days_in_month(fy, fm):
            fd = 1
            fm += 1
            if fm > 12:
                fy += 1
                fm = 1
        fw = (fw + 1) % 7
        date_key = f"{fy:04d}/{fm:02d}/{fd:02d}"
        cal_info = (
            future_calendar.loc[date_key] if date_key in future_calendar.index else None
        )
        holiday = bool(cal_info["has_holiday"]) if cal_info is not None else False
        event_count = int(cal_info["event_count"]) if cal_info is not None else 0
        event_titles = (
            str(cal_info["event_titles"]) if cal_info is not None else "Not in calendar"
        )
        nonholiday_event = (
            bool(cal_info["has_nonholiday_event"]) if cal_info is not None else False
        )
        if selected_family == "Baseline_RollingMean7":
            prediction = float(np.mean(hist[-7:]))
        else:
            x_future = make_future_features(
                fy, fm, fd, fw, holiday, nonholiday_event, event_count, hist
            )
            prediction = float(selected_model.predict(x_future)[0])
        prediction = max(0.0, prediction)
        forecast_rows.append(
            {
                "forecast_horizon_day": step,
                "jalali_date": date_key,
                "predicted_real_sales_thousand_toman": prediction,
                "has_holiday": int(holiday),
                "has_nonholiday_event": int(nonholiday_event),
                "event_count": event_count,
                "event_titles": event_titles,
            }
        )
        hist = np.append(hist, prediction)[-30:]

    forecast = pd.DataFrame(forecast_rows)
    # Approximate prediction interval from validation residual quantiles; not a formal guarantee.
    validation_residuals = np.asarray(y_val, float) - np.asarray(
        selected_validation_predictions, float
    )
    q05, q95 = np.quantile(validation_residuals, [0.05, 0.95])
    forecast["lower_90pct_approx"] = np.maximum(
        0, forecast["predicted_real_sales_thousand_toman"] + q05
    )
    forecast["upper_90pct_approx"] = np.maximum(
        forecast["lower_90pct_approx"],
        forecast["predicted_real_sales_thousand_toman"] + q95,
    )
    forecast["selected_model"] = selected_name
    forecast["forecast_origin_last_observed_date"] = origin_label
    save_csv(forecast, "recursive_sales_forecast_30_days.csv", index=False)
    save_csv(forecast.head(7), "recursive_sales_forecast_7_days.csv", index=False)

    summary_rows = []
    for horizon, subset in [(7, forecast.head(7)), (30, forecast)]:
        summary_rows.append(
            {
                "horizon_days": horizon,
                "forecast_total_real_sales_thousand_toman": subset[
                    "predicted_real_sales_thousand_toman"
                ].sum(),
                "average_daily_forecast_thousand_toman": subset[
                    "predicted_real_sales_thousand_toman"
                ].mean(),
                "forecast_min": subset["predicted_real_sales_thousand_toman"].min(),
                "forecast_max": subset["predicted_real_sales_thousand_toman"].max(),
            }
        )
    forecast_summary = pd.DataFrame(summary_rows)
    print(f"Forecast origin (latest recorded sales date): {origin_label}")
    print(
        "Future holidays/events are used only when present in the calendar file; otherwise they are assumed absent."
    )
    print(forecast_summary.round(2).to_string(index=False))
    save_csv(forecast_summary, "forecast_summary_7_30_days.csv", index=False)
    forecast.set_index("jalali_date")["predicted_real_sales_thousand_toman"].plot(
        figsize=(12, 5), marker="o"
    )
    plt.title(f"Recursive Real Sales Forecast - {selected_name}")
    plt.xlabel("Jalali date")
    plt.ylabel("Predicted real sales (thousand toman)")
    plt.xticks(rotation=60)
    plt.grid(alpha=0.25)
    save_current_plot("recursive_sales_forecast_30_days.png")

    print_section("MACHINE LEARNING COMPLETED")
    print(f"Selected model: {selected_name}")
    print(f"All outputs saved in: {OUTPUT_DIR}")

    generate_management_dashboard()


# ============================================================
# MANAGEMENT DASHBOARD (single HTML file)
# ============================================================


def generate_management_dashboard():
    """Build an offline HTML dashboard with management KPIs and analytics."""

    from html import escape

    # --------------------------------------------------------
    # 1. Helper functions
    # --------------------------------------------------------

    def read_table(filename, max_rows=30):
        path = OUTPUT_DIR / filename

        if not path.exists():
            return f"<p class='muted'>Not generated: {filename}</p>"

        try:
            table = pd.read_csv(path, encoding="utf-8-sig").head(max_rows)

            return table.to_html(
                index=False,
                border=0,
                classes="data-table",
                float_format=lambda x: f"{x:,.2f}",
            )

        except Exception as exc:
            return f"<p class='muted'>" f"Could not read {filename}: {exc}</p>"

    def read_text_report(filename):
        path = OUTPUT_DIR / filename

        if not path.exists():
            return f"<p class='muted'>Not generated: {filename}</p>"

        try:
            content = path.read_text(encoding="utf-8")

            return "<pre class='report-text'>" + escape(content) + "</pre>"

        except Exception as exc:
            return f"<p class='muted'>" f"Could not read {filename}: {exc}</p>"

    def chart(filename, title):
        if (OUTPUT_DIR / filename).exists():
            return (
                "<section class='panel'>"
                f"<h3>{title}</h3>"
                f"<img src='{filename}' alt='{title}'>"
                "</section>"
            )

        return ""

    def format_number(value):
        if pd.isna(value):
            return "N/A"
        return f"{value:,.2f}"

        # --------------------------------------------------------

    # Load sales anomaly detection results
    # --------------------------------------------------------

    anomaly_path = OUTPUT_DIR / "sales_anomalies.csv"

    anomalies = pd.DataFrame()
    anomaly_html = ""

    if anomaly_path.exists():

        try:
            anomalies = pd.read_csv(
                anomaly_path,
                encoding="utf-8-sig",
            )

            total_anomalies = len(anomalies)

            high_count = (
                anomalies["anomaly_type"].eq("Unusually High").sum()
                if "anomaly_type" in anomalies.columns
                else 0
            )

            low_count = (
                anomalies["anomaly_type"].eq("Unusually Low").sum()
                if "anomaly_type" in anomalies.columns
                else 0
            )

            severity_counts = (
                anomalies["anomaly_severity"].value_counts()
                if "anomaly_severity" in anomalies.columns
                else pd.Series(dtype=int)
            )
            anomaly_rate_path = OUTPUT_DIR / "anomaly_yearly_rate.csv"

            overall_anomaly_rate = 0.0

            if anomaly_rate_path.exists():
                yearly_rates = pd.read_csv(
                    anomaly_rate_path,
                    encoding="utf-8-sig",
                )

                total_valid_days = pd.to_numeric(
                    yearly_rates["valid_sales_days"],
                    errors="coerce",
                ).sum()

                total_detected = pd.to_numeric(
                    yearly_rates["anomaly_count"],
                    errors="coerce",
                ).sum()

                if total_valid_days > 0:
                    overall_anomaly_rate = (total_detected / total_valid_days) * 100
            anomaly_kpis = f"""
            <div class="kpi-grid">
                <section class="panel">
                    <div class="muted">Total Anomalies</div>
                    <div class="kpi-value">{total_anomalies:,}</div>
                </section>
                <section class="panel">
                    <div class="muted">Unusually High</div>
                    <div class="kpi-value">{high_count:,}</div>
                </section>
                <section class="panel">
                    <div class="muted">Unusually Low</div>
                    <div class="kpi-value">{low_count:,}</div>
                </section>
                <section class="panel">
                    <div class="muted">Very High Severity</div>
                    <div class="kpi-value">
                        {int(severity_counts.get("Very High", 0)):,}
                    </div>
                </section>
                                <section class="panel">
                    <div class="muted">Overall Anomaly Rate</div>
                    <div class="kpi-value">{overall_anomaly_rate:.2f}%</div>
                </section>
            </div>
            """

            anomaly_table = anomalies.head(5).to_html(
                index=False,
                border=0,
                classes="data-table",
                float_format=lambda x: f"{x:,.2f}",
            )

            full_anomaly_table = anomalies.to_html(
                index=False,
                border=0,
                classes="data-table",
                float_format=lambda x: f"{x:,.2f}",
            )

            anomaly_charts = (
                chart("anomalies_by_year.png", "Anomalies by Year")
                + chart("anomalies_by_month.png", "Anomalies by Month")
                + chart("anomalies_by_severity.png", "Anomalies by Severity")
                + chart("anomaly_rate_by_year.png", "Anomaly Rate by Year (%)")
                + chart("anomaly_rate_by_month.png", "Anomaly Rate by Month (%)")
            )

            anomaly_report_html = read_text_report("anomaly_management_report.txt")

            anomaly_html = (
                anomaly_kpis
                + anomaly_charts
                + "<h3>Detected Anomalies</h3>"
                + anomaly_table
                + "<details class='panel'>"
                + f"<summary>View all anomalies ({len(anomalies)} records)</summary>"
                + full_anomaly_table
                + "</details>"
                + "<details class='panel'>"
                + "<summary>View Management Analysis Report</summary>"
                + anomaly_report_html
                + "</details>"
            )
        except Exception as exc:
            anomaly_html = (
                "<p class='muted'>"
                f"Could not load anomaly data: {escape(str(exc))}"
                "</p>"
            )

    else:
        anomaly_html = (
            "<p class='muted'>"
            "Sales anomaly analysis has not been generated yet."
            "</p>"
        )
        # --------------------------------------------------------

    # 2. Load monthly data for KPIs
    # --------------------------------------------------------

    monthly_path = OUTPUT_DIR / "monthly_complete_series.csv"
    monthly_history_path = OUTPUT_DIR / "monthly_history.csv"
    metrics_path = OUTPUT_DIR / "monthly_backtest_metrics.csv"
    forecast_path = OUTPUT_DIR / "monthly_forecast_24_months.csv"

    monthly = pd.DataFrame()
    monthly_history = pd.DataFrame()
    metrics = pd.DataFrame()
    forecast = pd.DataFrame()

    # Load complete monthly data
    if monthly_path.exists():

        monthly = pd.read_csv(
            monthly_path,
            encoding="utf-8-sig",
        )

        monthly["real_sales_monthly"] = pd.to_numeric(
            monthly["real_sales_monthly"],
            errors="coerce",
        )

        monthly["month_key"] = pd.to_numeric(
            monthly["month_key"],
            errors="coerce",
        )

        monthly = monthly[
            monthly["is_complete"].astype(str).str.lower().isin(["true", "1", "yes"])
            & monthly["real_sales_monthly"].notna()
        ].copy()

        monthly = monthly.sort_values("month_key").reset_index(drop=True)

    # Load monthly history
    if monthly_history_path.exists():

        monthly_history = pd.read_csv(
            monthly_history_path,
            encoding="utf-8-sig",
        )

        if "real_sales_monthly" in monthly_history.columns:
            monthly_history["real_sales_monthly"] = pd.to_numeric(
                monthly_history["real_sales_monthly"],
                errors="coerce",
            )

        if "month_key" in monthly_history.columns:
            monthly_history["month_key"] = pd.to_numeric(
                monthly_history["month_key"],
                errors="coerce",
            )

    # Load backtesting metrics
    if metrics_path.exists():

        metrics = pd.read_csv(
            metrics_path,
            encoding="utf-8-sig",
        )

    # Load forecast
    if forecast_path.exists():

        forecast = pd.read_csv(
            forecast_path,
            encoding="utf-8-sig",
        )
    # --------------------------------------------------------
    # 3. Calculate KPI values
    # --------------------------------------------------------

    latest_sales = None
    latest_month = "N/A"
    previous_sales = None
    monthly_change = None
    average_sales = None
    best_sales = None
    best_month = "N/A"

    if not monthly.empty:

        latest_row = monthly.iloc[-1]

        latest_sales = float(latest_row["real_sales_monthly"])
        latest_month = str(latest_row["month_label"])

        average_sales = float(monthly["real_sales_monthly"].mean())

        best_row = monthly.loc[monthly["real_sales_monthly"].idxmax()]

        best_sales = float(best_row["real_sales_monthly"])
        best_month = str(best_row["month_label"])

        if len(monthly) >= 2:
            previous_sales = float(monthly.iloc[-2]["real_sales_monthly"])

            if previous_sales != 0:
                monthly_change = (
                    (latest_sales - previous_sales) / abs(previous_sales)
                ) * 100

    # --------------------------------------------------------
    # 4. Determine best forecasting model
    # --------------------------------------------------------

    best_model = "N/A"
    best_smape = None
    best_mae = None
    backtest_folds = None

    if not metrics.empty and "sMAPE_pct" in metrics.columns:

        metrics["sMAPE_pct"] = pd.to_numeric(
            metrics["sMAPE_pct"],
            errors="coerce",
        )

        valid_metrics = metrics.dropna(subset=["sMAPE_pct"])

        if not valid_metrics.empty:
            best_model_row = valid_metrics.loc[valid_metrics["sMAPE_pct"].idxmin()]

            best_model = str(best_model_row["model"])
            best_smape = float(best_model_row["sMAPE_pct"])

            if "MAE" in best_model_row:
                best_mae = float(best_model_row["MAE"])

            if "folds" in best_model_row:
                backtest_folds = int(best_model_row["folds"])

    # Use the model recorded in the actual forecast file when available.
    if not forecast.empty and "selected_model" in forecast.columns:
        selected_models = forecast["selected_model"].dropna()

        if not selected_models.empty:
            best_model = str(selected_models.iloc[0])

    # --------------------------------------------------------
    # 5. Build KPI cards
    # --------------------------------------------------------

    if monthly.empty:
        latest_value_text = "N/A"
        latest_period_text = "No complete monthly data"
        average_value_text = "N/A"
        best_value_text = "N/A"
        best_period_text = "N/A"
        change_value_text = "N/A"
        change_class = "neutral"
        change_description = "Insufficient data"
    else:
        latest_value_text = format_number(latest_sales)
        latest_period_text = escape(latest_month)

        average_value_text = format_number(average_sales)

        best_value_text = format_number(best_sales)
        best_period_text = escape(best_month)

        if monthly_change is not None:
            change_value_text = f"{monthly_change:+.2f}%"

            if monthly_change > 0:
                change_class = "positive"
                change_description = "Compared with previous complete month"
            elif monthly_change < 0:
                change_class = "negative"
                change_description = "Compared with previous complete month"
            else:
                change_class = "neutral"
                change_description = "No change from previous complete month"
        else:
            change_value_text = "N/A"
            change_class = "neutral"
            change_description = "Previous month unavailable"

    model_details = best_model

    if best_smape is not None:
        model_details += f" آ· sMAPE: {best_smape:.2f}%"

    if backtest_folds is not None:
        model_details += f" آ· Folds: {backtest_folds}"

    if best_mae is not None:
        model_details += f" آ· MAE: {best_mae:,.2f}"

    kpi_html = f"""
    <section class="kpi-grid">

        <div class="kpi-card">
            <div class="kpi-label">Latest Complete Month Sales</div>
            <div class="kpi-value">{latest_value_text}</div>
            <div class="kpi-description">{latest_period_text}</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Average Monthly Real Sales</div>
            <div class="kpi-value">{average_value_text}</div>
            <div class="kpi-description">Across all complete months</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Best Sales Month</div>
            <div class="kpi-value">{best_value_text}</div>
            <div class="kpi-description">{best_period_text}</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Monthly Sales Change</div>
            <div class="kpi-value {change_class}">
                {change_value_text}
            </div>
            <div class="kpi-description">{change_description}</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Selected Forecast Model</div>
            <div class="kpi-value model-value">{escape(best_model)}</div>
            <div class="kpi-description">{escape(model_details)}</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Complete Months Analyzed</div>
            <div class="kpi-value">{len(monthly):,}</div>
            <div class="kpi-description">
                {escape(latest_month) if not monthly.empty else "No complete months"}
            </div>
        </div>

    </section>
    """

    # --------------------------------------------------------
    # 5.1 Executive Insights
    # --------------------------------------------------------

    insight_items = []

    # Best and weakest complete months
    if not monthly.empty and len(monthly) >= 1:

        best_row = monthly.loc[monthly["real_sales_monthly"].idxmax()]

        weakest_row = monthly.loc[monthly["real_sales_monthly"].idxmin()]

        insight_items.append(
            (
                "Best sales month",
                f"{escape(str(best_row['month_label']))}: "
                f"{format_number(best_row['real_sales_monthly'])} "
                "thousand toman",
                "positive",
            )
        )

        insight_items.append(
            (
                "Weakest sales month",
                f"{escape(str(weakest_row['month_label']))}: "
                f"{format_number(weakest_row['real_sales_monthly'])} "
                "thousand toman",
                "neutral",
            )
        )

    else:
        insight_items.append(
            (
                "Monthly performance",
                "Not enough complete monthly data.",
                "neutral",
            )
        )

    # Latest month-over-month change
    if monthly_change is not None:

        if monthly_change > 0:
            trend_text = (
                f"Sales increased by {monthly_change:.2f}% "
                "compared with the previous complete month."
            )
            trend_class = "positive"

        elif monthly_change < 0:
            trend_text = (
                f"Sales decreased by {abs(monthly_change):.2f}% "
                "compared with the previous complete month."
            )
            trend_class = "negative"

        else:
            trend_text = (
                "Sales remained unchanged compared with " "the previous complete month."
            )
            trend_class = "neutral"

        insight_items.append(("Latest monthly change", trend_text, trend_class))

    else:
        insight_items.append(
            (
                "Latest monthly change",
                "Previous complete month is unavailable.",
                "neutral",
            )
        )

    # Recent three-month trend compared with previous three months
    if len(monthly) >= 6:

        recent_three = monthly["real_sales_monthly"].tail(3).mean()

        previous_three = monthly["real_sales_monthly"].iloc[-6:-3].mean()

        if previous_three != 0:

            recent_change = (
                (recent_three - previous_three) / abs(previous_three)
            ) * 100

            if recent_change > 2:
                recent_text = (
                    f"Recent three-month average is up "
                    f"{recent_change:.2f}% compared with "
                    "the preceding three months."
                )
                recent_class = "positive"

            elif recent_change < -2:
                recent_text = (
                    f"Recent three-month average is down "
                    f"{abs(recent_change):.2f}% compared with "
                    "the preceding three months."
                )
                recent_class = "negative"

            else:
                recent_text = (
                    f"Recent three-month average is broadly stable "
                    f"({recent_change:+.2f}%)."
                )
                recent_class = "neutral"

            insight_items.append(("Overall recent trend", recent_text, recent_class))

    else:
        insight_items.append(
            (
                "Overall recent trend",
                "At least six complete months are required "
                "to assess the recent trend.",
                "neutral",
            )
        )

    # Forecast model performance
    if best_smape is not None:

        model_text = (
            f"{best_model} achieved the lowest backtest sMAPE " f"of {best_smape:.2f}%"
        )

        if best_mae is not None:
            model_text += f", with MAE of {best_mae:,.2f}"

        if backtest_folds is not None:
            model_text += f", across {backtest_folds} folds"

        model_text += "."

        insight_items.append(("Forecast model performance", model_text, "neutral"))

    else:
        insight_items.append(
            (
                "Forecast model performance",
                "Backtest metrics are unavailable.",
                "neutral",
            )
        )

    # Incomplete months at the end of available history
    if not monthly_history.empty:

        history = monthly_history.copy()

        if "month_key" in history.columns:
            history = history.dropna(subset=["month_key"])
            history = history.sort_values("month_key")

        if "is_complete" in history.columns:

            history["is_complete"] = (
                history["is_complete"]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )

            incomplete = history.loc[~history["is_complete"]]

            if not incomplete.empty:

                last_incomplete = incomplete.iloc[-1]

                label = str(last_incomplete.get("month_label", "Unknown month"))

                valid_days = last_incomplete.get(
                    "valid_sales_days",
                    None,
                )

                expected_days = last_incomplete.get(
                    "expected_days",
                    None,
                )

                if pd.notna(valid_days) and pd.notna(expected_days):

                    quality_text = (
                        f"{label} is incomplete: "
                        f"{int(valid_days)} of "
                        f"{int(expected_days)} expected days "
                        "have valid sales data."
                    )

                else:
                    quality_text = (
                        f"Incomplete monthly data detected. "
                        f"Latest incomplete month: {label}."
                    )

                insight_items.append(
                    (
                        "Data quality warning",
                        quality_text,
                        "negative",
                    )
                )

            else:
                insight_items.append(
                    (
                        "Data quality",
                        "No incomplete months detected in monthly history.",
                        "positive",
                    )
                )

    else:
        insight_items.append(
            (
                "Data quality",
                "Monthly history file is unavailable.",
                "neutral",
            )
        )

    # Render insight cards
    insights_html = "<section class='insights-grid'>"

    for title, description, status in insight_items:

        insights_html += (
            "<div class='insight-card'>"
            f"<div class='insight-title'>{escape(title)}</div>"
            f"<div class='insight-description'>{escape(description)}</div>"
            f"<div class='insight-status {status}'>{escape(status.title())}</div>"
            "</div>"
        )

    insights_html += "</section>"

    # --------------------------------------------------------
    # 6. Dashboard tables
    # --------------------------------------------------------

    sections = [
        ("Selected model test metrics", "selected_model_test_metrics.csv"),
        ("Model comparison on held-out test", "model_test_comparison.csv"),
        ("Monthly real seasonality", "real_monthly_seasonality_complete_months.csv"),
        ("Weekday performance stability", "weekday_performance_stability.csv"),
        ("Complete-month performance", "complete_monthly_performance.csv"),
        ("7-day daily forecast", "recursive_sales_forecast_7_days.csv"),
        ("30-day daily forecast", "recursive_sales_forecast_30_days.csv"),
        ("Monthly forecasting model comparison", "monthly_backtest_metrics.csv"),
        ("24-month real sales forecast", "monthly_forecast_24_months.csv"),
        ("Top 20 prediction errors", "top_20_prediction_errors.csv"),
        ("Data quality by year", "data_quality_summary.csv"),
    ]

    table_html = "".join(
        (
            "<section class='panel'>"
            f"<h3>{title}</h3>"
            f"{read_table(filename, max_rows=30)}"
            "</section>"
        )
        for title, filename in sections
    )

    # --------------------------------------------------------
    # 7. Dashboard charts
    # --------------------------------------------------------

    charts_html = "".join(
        [
            chart(
                "best_model_actual_vs_predicted.png",
                "Actual vs predicted daily sales",
            ),
            chart(
                "best_model_error_distribution.png",
                "Daily prediction error distribution",
            ),
            chart(
                "best_model_test_timeline.png",
                "Daily model test period",
            ),
            chart(
                "real_seasonality_index.png",
                "Real monthly seasonality index",
            ),
            chart(
                "daily_sales_trend_calendar_days.png",
                "Daily sales trend",
            ),
            chart(
                "recursive_sales_forecast_30_days.png",
                "30-day recursive daily forecast",
            ),
            chart(
                "monthly_forecast_24_months.png",
                "24-month monthly sales forecast",
            ),
            chart(
                "monthly_real_sales_trend.png",
                "Historical Monthly Real Sales Trend",
            ),
            chart(
                "monthly_sales_growth.png",
                "Month-over-Month Sales Growth",
            ),
            chart(
                "monthly_sales_year_comparison.png",
                "Monthly Sales Comparison by Year",
            ),
        ]
    )

    monthly_report_html = (
        "<section class='panel'>"
        "<h3>Monthly forecasting report</h3>"
        f"{read_text_report('monthly_forecast_report.txt')}"
        "</section>"
    )

    # --------------------------------------------------------
    # Business recommendations section
    # --------------------------------------------------------

    recommendations_path = OUTPUT_DIR / "business_recommendations.csv"

    recommendations_html = ""

    if recommendations_path.exists():

        recommendations = pd.read_csv(
            recommendations_path,
            encoding="utf-8-sig",
        )

        if not recommendations.empty:

            priority_colors = {
                "High": "negative",
                "Medium": "neutral",
                "Low": "positive",
            }

            recommendation_cards = []

            for _, item in recommendations.iterrows():

                priority = (
                    "" if pd.isna(item.get("priority")) else str(item["priority"])
                )

                status_class = priority_colors.get(
                    priority,
                    "neutral",
                )

                title = escape(str(item.get("title", "")))

                evidence = escape(str(item.get("evidence", "")))

                action = escape(str(item.get("recommended_action", "")))

                safe_priority = escape(priority)

                recommendation_cards.append(f"""
                    <div class="insight-card">

                        <div class="insight-title">
                            {title}
                        </div>

                        <div class="insight-description">
                            <strong>Evidence:</strong>
                            {evidence}
                        </div>

                        <div class="insight-description">
                            <strong>Recommended action:</strong>
                            {action}
                        </div>

                        <div class="insight-status {status_class}">
                            Priority: {safe_priority}
                        </div>

                    </div>
                """)

            recommendations_html = (
                "<div class='insights-grid'>" + "".join(recommendation_cards) + "</div>"
            )

        else:
            recommendations_html = "<p>No business recommendations available.</p>"

    else:
        recommendations_html = "<p>Business recommendations file not found.</p>"

    # --------------------------------------------------------
    # Business Performance Scorecard
    # --------------------------------------------------------

    scorecard_path = OUTPUT_DIR / "business_performance_scorecard.csv"

    scorecard_html = ""

    if scorecard_path.exists():

        scorecard = pd.read_csv(
            scorecard_path,
            encoding="utf-8-sig",
        )

        required_columns = {
            "metric",
            "score",
            "weight",
            "evidence",
            "weighted_points",
        }

        if required_columns.issubset(scorecard.columns):

            for column in [
                "score",
                "weight",
                "weighted_points",
            ]:
                scorecard[column] = pd.to_numeric(
                    scorecard[column],
                    errors="coerce",
                )

            scorecard = scorecard.dropna(
                subset=[
                    "score",
                    "weight",
                    "weighted_points",
                ]
            )

            if not scorecard.empty:

                overall_score = scorecard["weighted_points"].sum()

                total_weight = scorecard["weight"].sum()

                score_cards = []

                for _, item in scorecard.iterrows():

                    metric_name = escape(str(item["metric"]))

                    evidence = escape(str(item["evidence"]))

                    metric_score = float(item["score"])
                    metric_weight = float(item["weight"])
                    weighted_points = float(item["weighted_points"])

                    score_cards.append(f"""
                        <div class="scorecard-item">

                            <div class="scorecard-title">
                                {metric_name}
                            </div>

                            <div class="scorecard-score">
                                {metric_score:.0f}
                                <span>/ 100</span>
                            </div>

                            <div class="scorecard-bar">
                                <div
                                    class="scorecard-bar-fill"
                                    style="width: {
                                        max(0, min(100, metric_score))
                                    :.1f}%"
                                ></div>
                            </div>

                            <div class="scorecard-evidence">
                                {evidence}
                            </div>

                            <div class="scorecard-meta">
                                Weight: {metric_weight:.0f}%
                                &nbsp; | &nbsp;
                                Weighted points:
                                {weighted_points:.1f}
                            </div>

                        </div>
                    """)

                scorecard_html = f"""
                    <div class="scorecard-summary">

                        <div class="scorecard-total">

                            <div class="scorecard-total-label">
                                Overall Business Performance Score
                            </div>

                            <div class="scorecard-total-value">
                                {overall_score:.1f}
                                <span>/ 100</span>
                            </div>

                            <div class="scorecard-total-description">
                                Score coverage: {total_weight:.0f}%
                            </div>

                        </div>

                    </div>

                    <div class="scorecard-grid">
                        {''.join(score_cards)}
                    </div>
                """

            else:
                scorecard_html = "<p>No valid scorecard metrics available.</p>"

        else:
            scorecard_html = "<p>Scorecard file is missing required columns.</p>"

    else:
        scorecard_html = "<p>Business performance scorecard file not found.</p>"

    # --------------------------------------------------------
    # 8. HTML
    # -------------------------------------------------------- # --------------------------------------------------------
    # Business recommendations section
    # --------------------------------------------------------

    recommendations_path = OUTPUT_DIR / "business_recommendations.csv"

    recommendations_html = ""

    if recommendations_path.exists():

        recommendations = pd.read_csv(
            recommendations_path,
            encoding="utf-8-sig",
        )

        if not recommendations.empty:

            priority_colors = {
                "High": "negative",
                "Medium": "neutral",
                "Low": "positive",
            }

            recommendation_cards = []

            for _, item in recommendations.iterrows():

                priority = str(item["priority"])

                status_class = priority_colors.get(
                    priority,
                    "neutral",
                )

                recommendation_cards.append(f"""
                    <div class="insight-card">
                        <div class="insight-title">
                            {item['title']}
                        </div>

                        <div class="insight-description">
                            <strong>Evidence:</strong>
                            {item['evidence']}
                        </div>

                        <div class="insight-description">
                            <strong>Recommended action:</strong>
                            {item['recommended_action']}
                        </div>

                        <div class="insight-status {status_class}">
                            Priority: {priority}
                        </div>
                    </div>
                    """)

            recommendations_html = (
                "<div class='insights-grid'>" + "".join(recommendation_cards) + "</div>"
            )

        else:
            recommendations_html = "<p>No business recommendations available.</p>"

    else:
        recommendations_html = "<p>Business recommendations file not found.</p>"
        # --------------------------------------------------------
    # Business Performance Scorecard
    # --------------------------------------------------------

    scorecard_path = OUTPUT_DIR / "business_performance_scorecard.csv"

    scorecard_html = ""

    if scorecard_path.exists():

        scorecard = pd.read_csv(
            scorecard_path,
            encoding="utf-8-sig",
        )

        required_columns = {
            "metric",
            "score",
            "weight",
            "evidence",
            "weighted_points",
        }

        if required_columns.issubset(scorecard.columns):

            for column in [
                "score",
                "weight",
                "weighted_points",
            ]:
                scorecard[column] = pd.to_numeric(
                    scorecard[column],
                    errors="coerce",
                )

            scorecard = scorecard.dropna(
                subset=[
                    "score",
                    "weight",
                    "weighted_points",
                ]
            )

            if not scorecard.empty:

                overall_score = scorecard["weighted_points"].sum()

                total_weight = scorecard["weight"].sum()

                score_cards = []

                for _, item in scorecard.iterrows():

                    metric_name = escape(str(item["metric"]))
                    evidence = escape(str(item["evidence"]))

                    metric_score = float(item["score"])
                    metric_weight = float(item["weight"])
                    weighted_points = float(item["weighted_points"])

                    score_cards.append(f"""
                        <div class="scorecard-item">

                            <div class="scorecard-title">
                                {metric_name}
                            </div>

                            <div class="scorecard-score">
                                {metric_score:.0f}
                                <span>/ 100</span>
                            </div>

                            <div class="scorecard-bar">
                                <div
                                    class="scorecard-bar-fill"
                                    style="width: {max(0, min(100, metric_score)):.1f}%"
                                ></div>
                            </div>

                            <div class="scorecard-evidence">
                                {evidence}
                            </div>

                            <div class="scorecard-meta">
                                Weight: {metric_weight:.0f}%
                                &nbsp; | &nbsp;
                                Weighted points: {weighted_points:.1f}
                            </div>

                        </div>
                    """)

                scorecard_html = f"""
                    <div class="scorecard-summary">

                        <div class="scorecard-total">
                            <div class="scorecard-total-label">
                                Overall Business Performance Score
                            </div>

                            <div class="scorecard-total-value">
                                {overall_score:.1f}
                                <span>/ 100</span>
                            </div>

                            <div class="scorecard-total-description">
                                Score coverage: {total_weight:.0f}%
                            </div>
                        </div>

                    </div>

                    <div class="scorecard-grid">
                        {''.join(score_cards)}
                    </div>
                """

        else:
            scorecard_html = "<p>Scorecard file is missing required columns.</p>"

    else:
        scorecard_html = "<p>Business performance scorecard file not found.</p>"

    # --------------------------------------------------------
    # SALES VOLATILITY AND RISK ANALYSIS
    # --------------------------------------------------------

    volatility_html = ""

    volatility_risk_path = OUTPUT_DIR / "sales_volatility_monthly_risk.csv"
    volatility_all_path = OUTPUT_DIR / "sales_volatility_monthly_all.csv"
    volatility_report_path = OUTPUT_DIR / "sales_volatility_risk_report.txt"

    if volatility_risk_path.exists() and volatility_all_path.exists():

        try:
            volatility = pd.read_csv(
                volatility_risk_path,
                encoding="utf-8-sig",
            )

            volatility_all = pd.read_csv(
                volatility_all_path,
                encoding="utf-8-sig",
            )

            complete_volatility = volatility[
                volatility["is_complete"].astype(str).str.lower().eq("true")
            ].copy()

            if not complete_volatility.empty:

                latest_risk = complete_volatility.iloc[-1]

                risk_counts = complete_volatility["risk_level"].value_counts()

                high_count = int(risk_counts.get("High", 0))
                moderate_count = int(risk_counts.get("Moderate", 0))
                low_count = int(risk_counts.get("Low", 0))
                insufficient_count = int(risk_counts.get("Insufficient data", 0))

                risk_kpis = f"""
                    <div class="kpi-grid">

                        <div class="kpi-card">
                            <div class="muted">High-Risk Months</div>
                            <div class="kpi-value">{high_count}</div>
                        </div>

                        <div class="kpi-card">
                            <div class="muted">Moderate-Risk Months</div>
                            <div class="kpi-value">{moderate_count}</div>
                        </div>

                        <div class="kpi-card">
                            <div class="muted">Low-Risk Months</div>
                            <div class="kpi-value">{low_count}</div>
                        </div>

                        <div class="kpi-card">
                            <div class="muted">Latest Risk Level</div>
                            <div class="kpi-value">
                                {escape(str(latest_risk["risk_level"]))}
                            </div>
                            <div class="muted">
                                {escape(str(latest_risk["month_key"]))}
                            </div>
                        </div>

                    </div>
                """

                volatility_charts = (
                    chart(
                        "monthly_real_sales_volatility.png",
                        "Monthly Real Sales and Volatility",
                    )
                    + chart(
                        "monthly_volatility_3m.png",
                        "Three-Month Rolling Volatility",
                    )
                    + chart(
                        "daily_rolling_volatility.png",
                        "30-Day Rolling Daily Volatility",
                    )
                )

                display_columns = [
                    "month_key",
                    "real_sales_monthly",
                    "volatility_3m_pct",
                    "sales_momentum_pct",
                    "drawdown_pct",
                    "risk_score",
                    "risk_level",
                ]

                risk_table_data = complete_volatility[display_columns].copy()

                risk_table_data = risk_table_data.rename(
                    columns={
                        "month_key": "Month",
                        "real_sales_monthly": "Real Sales",
                        "volatility_3m_pct": "3M Volatility (%)",
                        "sales_momentum_pct": "Sales Momentum (%)",
                        "drawdown_pct": "Drawdown (%)",
                        "risk_score": "Risk Score",
                        "risk_level": "Risk Level",
                    }
                )

                numeric_columns = [
                    "Real Sales",
                    "3M Volatility (%)",
                    "Sales Momentum (%)",
                    "Drawdown (%)",
                    "Risk Score",
                ]

                for column in numeric_columns:
                    risk_table_data[column] = pd.to_numeric(
                        risk_table_data[column],
                        errors="coerce",
                    ).round(2)

                recent_risk_table = risk_table_data.tail(10).to_html(
                    index=False,
                    border=0,
                    classes="data-table",
                    na_rep="N/A",
                    escape=True,
                )

                full_risk_table = risk_table_data.to_html(
                    index=False,
                    border=0,
                    classes="data-table",
                    na_rep="N/A",
                    escape=True,
                )

                risk_report_html = ""

                if volatility_report_path.exists():
                    risk_report_html = read_text_report(
                        "sales_volatility_risk_report.txt"
                    )

                volatility_html = f"""
                    <div class="panel">

                        <h3>Risk Overview</h3>

                        {risk_kpis}

                        <p class="muted">
                            Months with insufficient data are not classified
                            as low risk.
                        </p>

                    </div>

                    <div class="panel">

                        <h3>Volatility Charts</h3>

                        <div class="grid">
                            {volatility_charts}
                        </div>

                    </div>

                    <div class="panel">

                        <h3>Monthly Risk History</h3>

                        {recent_risk_table}

                        <details>
                            <summary>
                                View full monthly history
                                ({len(risk_table_data)} months)
                            </summary>

                            {full_risk_table}

                        </details>

                    </div>

                    <div class="panel">

                        <h3>Risk Management Report</h3>

                        <details>
                            <summary>View full risk management report</summary>

                            {risk_report_html}

                        </details>

                    </div>
                """

            else:
                volatility_html = "<p>No complete monthly risk records available.</p>"

        except Exception as exc:
            volatility_html = (
                "<p>Could not load volatility analysis: " f"{escape(str(exc))}</p>"
            )

    else:
        volatility_html = (
            "<p>Sales volatility analysis files have not been generated yet.</p>"
        )

    # --------------------------------------------------------
    # 8. HTML
    # --------------------------------------------------------

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>Smart Retail Analytics Dashboard</title>

<style>
:root {{
    --bg: #f4f6f8;
    --card: #ffffff;
    --ink: #17212b;
    --muted: #667085;
    --line: #e5e9ef;
    --accent: #315b7d;
}}

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 14px/1.55 Segoe UI, Arial, sans-serif;
}}

header {{
    padding: 28px 4vw;
    background: #142b3b;
    color: #fff;
}}

header h1 {{
    margin: 0 0 6px;
    font-size: 25px;
}}

header p {{
    margin: 0;
    color: #d4e0e8;
}}

main {{
    padding: 22px 4vw;
    max-width: 1600px;
    margin: auto;
}}

.grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 16px;
}}

.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 16px;
    margin: 16px 0 28px;
}}


.insights-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px;
    margin: 20px 0 30px;
}}

.insight-card {{
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}}

.insight-title {{
    font-size: 14px;
    font-weight: 700;
    color: #374151;
    margin-bottom: 12px;
}}

.insight-description {{
    font-size: 14px;
    line-height: 1.8;
    color: #4b5563;
}}

.insight-status {{
    display: inline-block;
    margin-top: 14px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
}}

.insight-status.positive {{
    color: #15803d;
}}

.insight-status.negative {{
    color: #b91c1c;
}}

.insight-status.neutral {{
    color: #6b7280;
}}

.scorecard-summary {{
    margin: 16px 0;
}}

.scorecard-total {{
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 22px;
    text-align: center;
}}

.scorecard-total-label {{
    color: var(--muted);
    font-size: 14px;
    font-weight: 600;
}}

.scorecard-total-value {{
    font-size: 38px;
    font-weight: 700;
    color: var(--ink);
    margin: 8px 0;
}}

.scorecard-total-value span {{
    font-size: 18px;
    color: var(--muted);
}}

.scorecard-total-description {{
    color: var(--muted);
    font-size: 12px;
}}

.scorecard-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 16px;
    margin: 16px 0 28px;
}}

.scorecard-item {{
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 18px;
}}

.scorecard-title {{
    font-size: 14px;
    font-weight: 700;
    color: #374151;
    min-height: 42px;
}}

.scorecard-score {{
    font-size: 30px;
    font-weight: 700;
    color: var(--ink);
    margin: 8px 0;
}}

.scorecard-score span {{
    font-size: 14px;
    color: var(--muted);
}}

.scorecard-bar {{
    width: 100%;
    height: 9px;
    background: #e9edf2;
    border-radius: 20px;
    overflow: hidden;
    margin: 12px 0;
}}

.scorecard-bar-fill {{
    height: 100%;
    background: var(--accent);
    border-radius: 20px;
}}

.scorecard-evidence {{
    color: #4b5563;
    font-size: 12px;
    line-height: 1.8;
    min-height: 42px;
    margin-top: 12px;
}}

.scorecard-meta {{
    color: var(--muted);
    font-size: 11px;
    margin-top: 12px;
    border-top: 1px solid var(--line);
    padding-top: 10px;
}}
.kpi-card {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px;
    min-height: 135px;
}}

.kpi-label {{
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 12px;
}}

.kpi-value {{
    font-size: 25px;
    font-weight: 700;
    color: var(--ink);
    overflow-wrap: anywhere;
}}

.kpi-description {{
    color: var(--muted);
    font-size: 12px;
    margin-top: 8px;
}}

.kpi-value.positive {{
    color: #16834a;
}}

.kpi-value.negative {{
    color: #c0392b;
}}

.kpi-value.neutral {{
    color: var(--ink);
}}

.kpi-value.model-value {{
    font-size: 21px;
}}

.panel {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
    overflow: auto;
}}

h2 {{
    font-size: 19px;
    margin: 26px 0 12px;
}}

h3 {{
    font-size: 16px;
    margin: 0 0 12px;
}}

.data-table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
    white-space: nowrap;
}}

.data-table th,
.data-table td {{
    padding: 7px 9px;
    border-bottom: 1px solid var(--line);
    text-align: right;
}}

.data-table th {{
    background: #eef2f6;
    color: #263746;
    position: sticky;
    top: 0;
}}

img {{
    width: 100%;
    height: auto;
    display: block;
}}

.muted {{
    color: var(--muted);
}}

.report-text {{
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font-family: Consolas, monospace;
    font-size: 12px;
    color: #344054;
}}

.notice {{
    background: #fff8e8;
    border: 1px solid #f0dfb5;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 16px 0;
    color: #694d16;
}}

footer {{
    color: var(--muted);
    padding: 20px 0;
    line-height: 1.8;
}}

@media (max-width: 600px) {{
    .grid,
    .kpi-grid {{
        grid-template-columns: 1fr;
    }}

    main {{
        padding: 16px;
    }}
}}
</style>
</head>

<body>

<header>
    <h1>Smart Retail Analytics</h1>
    <p>Management dashboard آ· Daily and monthly sales analytics</p>
</header>

<main>

    <h2>Management KPIs</h2>

{kpi_html}

<h2>Executive Insights</h2>

{insights_html}
<h2>Business Recommendations</h2>

{recommendations_html}

<h2>Business Performance Scorecard</h2>

{scorecard_html}
<h2>Sales Volatility and Risk Analysis</h2>

{volatility_html}
<h2>Sales Anomaly Detection</h2>

<div class="panel">
    <p class="muted">
        Historical sales anomalies detected using robust
        weekday-based statistical analysis.
    </p>

    {anomaly_html}
</div>
<h2>Key results and forecasts</h2>

    <div class="grid">
        {table_html}
    </div>

    <h2>Monthly forecasting report</h2>

    {monthly_report_html}

    <h2>Charts and diagnostics</h2>

    <div class="grid">
        {charts_html}
    </div>

    <div class="notice">
        <strong>Forecast interpretation:</strong>
        Monthly forecasts are based on the latest contiguous
        sequence of complete months available in the source data.
        They are historical forecasts and should not be interpreted
        as current forecasts unless the underlying sales data has
        been updated. Forecast ranges are approximate and are not
        guaranteed confidence intervals.
    </div>

    <footer>
        Daily and monthly real sales are expressed in thousand toman
        at the purchasing power of the year 1400.

        Daily recursive forecasts and monthly forecasts use
        different forecasting procedures.

        Model performance metrics describe historical backtesting
        results and do not guarantee future accuracy.
    </footer>

</main>

</body>
</html>
"""

    path = OUTPUT_DIR / "dashboard.html"
    path.write_text(html, encoding="utf-8")

    print(f"Saved management dashboard: {path}")


# ============================================================
# MAIN
# ============================================================
def main():
    """
    Main execution function.
    Runs the complete Smart Retail Analytics pipeline.
    """

    print("\n" + "=" * 70)
    print("SMART RETAIL ANALYTICS - STARTING")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Prepare data
    # --------------------------------------------------------
    print("\n[1/5] Preparing sales and calendar data...")

    df, calendar = prepare_data()

    print("Data preparation completed.")

    # --------------------------------------------------------
    # 2. Run regression and machine learning
    # --------------------------------------------------------
    print("\n[2/5] Running regression and machine learning...")

    run_regression_and_ml(df, calendar)

    print("Regression and machine learning completed.")

    # --------------------------------------------------------
    # 3. Run monthly forecasting
    # --------------------------------------------------------
    print("\n[3/5] Running monthly forecasting...")

    monthly_results = run_monthly_forecasting(
        df,
        OUTPUT_DIR,
    )

    print("Monthly forecasting completed.")

    # --------------------------------------------------------
    # 4. Generate business recommendations
    # --------------------------------------------------------
    print("\n[4/5] Generating business recommendations...")

    recommendations = generate_business_recommendations(OUTPUT_DIR)

    print(f"Business recommendations generated: " f"{len(recommendations)}")
    # --------------------------------------------------------
    # 5. Generate business performance scorecard
    # --------------------------------------------------------
    print("\n[5/6] Generating business performance scorecard...")

    scorecard = generate_business_scorecard(OUTPUT_DIR)

    print(f"Business performance scorecard generated: " f"{len(scorecard)} metrics")

    # --------------------------------------------------------
    # 6. Generate management dashboard
    # --------------------------------------------------------
    print("\n[6/6] Generating management dashboard...")
    # --------------------------------------------------------
    # 5. Generate management dashboard
    # --------------------------------------------------------
    print("\n[5/5] Generating management dashboard...")

    generate_management_dashboard()

    print("Dashboard generation completed.")

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("ALL ANALYSES COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
