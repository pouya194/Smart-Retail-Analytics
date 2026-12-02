from pathlib import Path
import jdatetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from main import prepare_data

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved: {path.name}")


def jalali_month_days(year, month):
    """Return the correct number of days in a Jalali month."""

    year = int(year)
    month = int(month)

    if 1 <= month <= 6:
        return 31

    if 7 <= month <= 11:
        return 30

    try:
        jdatetime.date(year, 12, 30)
        return 30
    except ValueError:
        return 29


def calculate_monthly_data(df):
    """
    Calculate monthly real sales and risk metrics.
    Use Jalali calendar and consecutive complete months only.
    """

    data = df.copy()

    data["real_sales_thousand_toman"] = pd.to_numeric(
        data["real_sales_thousand_toman"],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "year",
            "month",
            "real_sales_thousand_toman",
        ]
    ).copy()

    data = data[data["real_sales_thousand_toman"] >= 0]

    monthly = data.groupby(
        ["year", "month"],
        as_index=False,
    ).agg(
        real_sales_monthly=(
            "real_sales_thousand_toman",
            "sum",
        ),
        valid_days=(
            "real_sales_thousand_toman",
            "count",
        ),
    )

    monthly["expected_days"] = monthly.apply(
        lambda row: jalali_month_days(
            row["year"],
            row["month"],
        ),
        axis=1,
    )

    monthly["is_complete"] = monthly["valid_days"] == monthly["expected_days"]

    monthly = monthly.sort_values(["year", "month"]).reset_index(drop=True)

    monthly["month_index"] = monthly["year"].astype(int) * 12 + monthly["month"].astype(
        int
    )

    monthly["month_key"] = (
        monthly["year"].astype(int).astype(str)
        + "-"
        + monthly["month"].astype(int).astype(str).str.zfill(2)
    )

    # Incomplete months must not participate in volatility calculations.
    monthly["complete_sales"] = monthly["real_sales_monthly"].where(
        monthly["is_complete"]
    )

    # Calculate change only when both adjacent months are complete.
    previous_complete = (
        monthly["is_complete"]
        & monthly["is_complete"].shift(1, fill_value=False)
        & (monthly["month_index"].diff() == 1)
    )

    monthly["monthly_change_pct"] = np.nan

    monthly.loc[
        previous_complete,
        "monthly_change_pct",
    ] = (
        monthly.loc[previous_complete, "complete_sales"]
        / monthly["complete_sales"].shift(1).loc[previous_complete]
        - 1
    ) * 100

    # Rolling metrics use the full monthly timeline.
    monthly["volatility_3m_pct"] = (
        monthly["monthly_change_pct"].rolling(3, min_periods=3).std()
    )

    monthly["rolling_mean_3m"] = (
        monthly["complete_sales"].rolling(3, min_periods=3).mean()
    )

    monthly["rolling_std_3m"] = (
        monthly["complete_sales"].rolling(3, min_periods=3).std()
    )

    monthly["sales_momentum_pct"] = (
        monthly["complete_sales"] / monthly["rolling_mean_3m"] - 1
    ) * 100

    monthly["running_peak"] = monthly["complete_sales"].cummax()

    monthly["drawdown_pct"] = (
        monthly["complete_sales"] / monthly["running_peak"] - 1
    ) * 100

    complete = monthly[monthly["is_complete"]].copy()

    return monthly, complete


def classify_monthly_risk(monthly):
    """
    Classify monthly risk.
    Months without sufficient rolling metrics are not classified.
    """

    result = monthly.copy()

    result["risk_score"] = np.nan

    valid = (
        result[
            [
                "volatility_3m_pct",
                "sales_momentum_pct",
                "drawdown_pct",
            ]
        ]
        .notna()
        .all(axis=1)
    )

    result.loc[valid, "risk_score"] = 0

    result.loc[
        valid & (result["volatility_3m_pct"] >= 25),
        "risk_score",
    ] += 2

    result.loc[
        valid & result["volatility_3m_pct"].between(15, 25, inclusive="left"),
        "risk_score",
    ] += 1

    result.loc[
        valid & (result["sales_momentum_pct"] <= -20),
        "risk_score",
    ] += 2

    result.loc[
        valid & result["sales_momentum_pct"].between(-20, -10, inclusive="right"),
        "risk_score",
    ] += 1

    result.loc[
        valid & (result["drawdown_pct"] <= -30),
        "risk_score",
    ] += 2

    result.loc[
        valid & result["drawdown_pct"].between(-30, -15, inclusive="right"),
        "risk_score",
    ] += 1

    result["risk_level"] = np.select(
        [
            ~valid,
            result["risk_score"] >= 4,
            result["risk_score"] >= 2,
        ],
        [
            "Insufficient data",
            "High",
            "Moderate",
        ],
        default="Low",
    )

    return result


def calculate_daily_volatility(df):
    """
    Calculate daily volatility using all valid Jalali sales dates.
    Convert Jalali dates to Gregorian dates for accurate date gaps.
    """

    daily = df[
        [
            "jalali_date",
            "year",
            "month",
            "real_sales_thousand_toman",
        ]
    ].copy()

    daily["real_sales_thousand_toman"] = pd.to_numeric(
        daily["real_sales_thousand_toman"],
        errors="coerce",
    )

    daily = daily.dropna(
        subset=[
            "jalali_date",
            "real_sales_thousand_toman",
        ]
    ).copy()

    daily = daily[daily["real_sales_thousand_toman"] >= 0].copy()

    # Convert Jalali dates to Gregorian dates
    daily["sort_date"] = daily["jalali_date"].apply(
        lambda value: jdatetime.date(
            int(str(value).replace("-", "/").split("/")[0]),
            int(str(value).replace("-", "/").split("/")[1]),
            int(str(value).replace("-", "/").split("/")[2]),
        ).togregorian()
    )

    daily["sort_date"] = pd.to_datetime(daily["sort_date"])

    daily = daily.sort_values("sort_date").reset_index(drop=True)

    # Calculate actual calendar-day gaps
    daily["date_gap_days"] = daily["sort_date"].diff().dt.days

    # Calculate daily change only for consecutive calendar days
    previous_sales = daily["real_sales_thousand_toman"].shift(1)

    daily["daily_change_pct"] = np.where(
        (daily["date_gap_days"] == 1) & (previous_sales > 0),
        (daily["real_sales_thousand_toman"] / previous_sales - 1) * 100,
        np.nan,
    )

    daily["rolling_volatility_30d"] = (
        daily["daily_change_pct"].rolling(30, min_periods=15).std()
    )

    return daily


def create_charts(monthly, daily):
    """
    Generate management charts.
    """

    complete = monthly[monthly["is_complete"]].copy()

    if not complete.empty:

        plt.figure(figsize=(14, 6))

        plt.plot(
            complete["month_key"],
            complete["real_sales_monthly"],
            marker="o",
        )

        plt.title("Monthly Real Sales")
        plt.xlabel("Jalali Month")
        plt.ylabel("Real Sales (Thousand Toman)")
        plt.xticks(rotation=75)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "monthly_real_sales_volatility.png",
            dpi=150,
        )

        plt.close()

        plt.figure(figsize=(14, 6))

        plt.plot(
            complete["month_key"],
            complete["volatility_3m_pct"],
            marker="o",
        )

        plt.title("Three-Month Sales Volatility")
        plt.xlabel("Jalali Month")
        plt.ylabel("Volatility (%)")
        plt.xticks(rotation=75)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "monthly_volatility_3m.png",
            dpi=150,
        )

        plt.close()

        plt.figure(figsize=(14, 6))

        plt.plot(
            complete["month_key"],
            complete["drawdown_pct"],
            marker="o",
        )

        plt.axhline(0, linewidth=1)
        plt.title("Monthly Sales Drawdown")
        plt.xlabel("Jalali Month")
        plt.ylabel("Drawdown (%)")
        plt.xticks(rotation=75)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "monthly_sales_drawdown.png",
            dpi=150,
        )

        plt.close()

    valid_daily = daily.dropna(subset=["rolling_volatility_30d"])

    if not valid_daily.empty:

        plt.figure(figsize=(14, 6))

        plt.plot(
            valid_daily["jalali_date"],
            valid_daily["rolling_volatility_30d"],
        )

        plt.title("30-Day Rolling Daily Sales Volatility")
        plt.xlabel("Jalali Date")
        plt.ylabel("Daily Change Volatility (%)")
        plt.xticks(
            range(0, len(valid_daily), max(1, len(valid_daily) // 12)),
            valid_daily["jalali_date"].iloc[:: max(1, len(valid_daily) // 12)],
            rotation=45,
        )

        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "daily_rolling_volatility.png",
            dpi=150,
        )

        plt.close()


def create_report(monthly, daily):
    """
    Create a management report.
    """

    complete = monthly[monthly["is_complete"]].copy()

    report = []

    report.append("=" * 70)
    report.append("SALES VOLATILITY AND RISK ANALYSIS")
    report.append("=" * 70)

    report.append("")
    report.append("DATA OVERVIEW")

    report.append(f"Complete months analyzed: {len(complete)}")

    report.append(f"Valid daily sales observations: {len(daily)}")

    report.append(f"Missing or invalid sales days excluded: " f"{2557 - len(daily)}")

    if not complete.empty:

        report.append("")
        report.append("MONTHLY SALES VOLATILITY")

        report.append(
            f"Average monthly real sales: "
            f"{complete['real_sales_monthly'].mean():,.2f}"
        )

        report.append(
            f"Monthly sales standard deviation: "
            f"{complete['real_sales_monthly'].std():,.2f}"
        )

        report.append(
            f"Average 3-month volatility: "
            f"{complete['volatility_3m_pct'].mean():.2f}%"
        )

        worst = complete.loc[complete["drawdown_pct"].idxmin()]

        report.append("")
        report.append("MAXIMUM DRAWDOWN")

        report.append(f"Month: {worst['month_key']}")

        report.append(f"Drawdown: {worst['drawdown_pct']:.2f}%")

        report.append("")
        report.append("RISK CLASSIFICATION")

        risk_counts = complete["risk_level"].value_counts()

        for level in ["High", "Moderate", "Low", "Insufficient data"]:
            report.append(f"{level}: {int(risk_counts.get(level, 0))}")

        report.append("")
        report.append("LATEST MONTHLY RISK")

        classified = complete[complete["risk_level"].isin(["High", "Moderate", "Low"])]

        if not classified.empty:
            latest = classified.iloc[-1]

            report.append(f"Month: {latest['month_key']}")
            report.append(f"Risk level: {latest['risk_level']}")
            report.append(f"Risk score: {latest['risk_score']}")
        else:
            report.append("No month has sufficient data for risk classification.")

    report.append("")
    report.append("METHODOLOGY AND LIMITATIONS")

    report.append("- Sales values are adjusted to the 1400 price level.")

    report.append("- Monthly analysis includes complete months only.")

    report.append("- Daily changes are calculated only across consecutive dates.")

    report.append("- Zero sales are retained as valid observations.")

    report.append("- Missing sales values are excluded.")

    report.append("- Risk thresholds are management heuristics, not probabilities.")

    report.append("- Sales volatility does not establish its underlying cause.")

    report.append(
        "- Inventory, customer count, prices and profit margins " "are not available."
    )

    report.append("=" * 70)

    report_path = OUTPUT_DIR / "sales_volatility_risk_report.txt"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Saved: {report_path.name}")


def main():

    print_section("SALES VOLATILITY AND RISK ANALYSIS")

    sales, calendar = prepare_data()

    sales["real_sales_thousand_toman"] = pd.to_numeric(
        sales["real_sales_thousand_toman"],
        errors="coerce",
    )

    sales = sales.dropna(subset=["year", "month"]).copy()

    monthly, complete_monthly = calculate_monthly_data(sales)

    if complete_monthly.empty:
        raise ValueError("No complete months available for volatility analysis.")

    complete_monthly = classify_monthly_risk(complete_monthly)

    daily = calculate_daily_volatility(sales)

    print_section("ANALYSIS SUMMARY")

    print(f"Monthly records: {len(monthly):,}")

    print(f"Complete months: " f"{len(complete_monthly):,}")

    print(f"Valid daily records: " f"{len(daily):,}")

    print(f"High-risk months: " f"{(complete_monthly['risk_level'] == 'High').sum():,}")

    print(
        f"Moderate-risk months: "
        f"{(complete_monthly['risk_level'] == 'Moderate').sum():,}"
    )

    print(f"Low-risk months: " f"{(complete_monthly['risk_level'] == 'Low').sum():,}")

    save_csv(
        monthly,
        "sales_volatility_monthly_all.csv",
    )

    save_csv(
        complete_monthly,
        "sales_volatility_monthly_risk.csv",
    )

    save_csv(
        daily,
        "sales_volatility_daily.csv",
    )

    create_charts(
        complete_monthly,
        daily,
    )

    create_report(
        complete_monthly,
        daily,
    )

    print_section("SALES VOLATILITY AND RISK ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
