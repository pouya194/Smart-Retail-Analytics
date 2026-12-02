from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from main import prepare_data

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

ANOMALY_FILE = OUTPUT_DIR / "sales_anomalies.csv"


def save_csv(df, filename):
    df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
    )


def main():

    print("\n" + "=" * 65)
    print("SALES ANOMALY RATE ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Load valid daily sales from the original pipeline
    # --------------------------------------------------

    sales, calendar = prepare_data()

    sales["real_sales_thousand_toman"] = pd.to_numeric(
        sales["real_sales_thousand_toman"],
        errors="coerce",
    )

    valid_sales = sales[
        sales["real_sales_thousand_toman"].notna()
        & sales["real_sales_thousand_toman"].ge(0)
    ].copy()

    valid_sales["year"] = pd.to_numeric(valid_sales["year"], errors="coerce")

    valid_sales["month"] = pd.to_numeric(valid_sales["month"], errors="coerce")

    valid_sales = valid_sales.dropna(subset=["year", "month", "jalali_date"]).copy()

    valid_sales["year"] = valid_sales["year"].astype(int)
    valid_sales["month"] = valid_sales["month"].astype(int)
    valid_sales["jalali_date"] = valid_sales["jalali_date"].astype(str).str.strip()

    if valid_sales["jalali_date"].duplicated().any():
        raise ValueError("Duplicate valid sales dates detected.")

    # --------------------------------------------------
    # 2. Load detected anomalies
    # --------------------------------------------------

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(ANOMALY_FILE)

    anomalies = pd.read_csv(
        ANOMALY_FILE,
        encoding="utf-8-sig",
    )

    anomalies["jalali_date"] = anomalies["jalali_date"].astype(str).str.strip()

    if anomalies["jalali_date"].duplicated().any():
        raise ValueError("Duplicate anomaly dates detected.")

    # Every detected anomaly must belong to a valid sales day.
    unmatched_anomalies = anomalies[
        ~anomalies["jalali_date"].isin(valid_sales["jalali_date"])
    ]

    if not unmatched_anomalies.empty:
        raise ValueError(
            f"{len(unmatched_anomalies)} anomalies do not match " "valid sales dates."
        )

    print(f"\nValid sales days: {len(valid_sales):,}")
    print(f"Detected anomalies: {len(anomalies):,}")

    # --------------------------------------------------
    # 3. Overall anomaly rate
    # --------------------------------------------------

    total_valid_days = len(valid_sales)
    total_anomalies = len(anomalies)

    overall_rate = total_anomalies / total_valid_days * 100 if total_valid_days else 0

    print(f"Overall anomaly rate: {overall_rate:.2f}%")

    # --------------------------------------------------
    # 4. Yearly anomaly rate
    # --------------------------------------------------

    yearly_valid = valid_sales.groupby("year").size().rename("valid_sales_days")

    yearly_anomalies = anomalies.groupby("year").size().rename("anomaly_count")

    yearly = (
        pd.concat(
            [yearly_valid, yearly_anomalies],
            axis=1,
        )
        .fillna(0)
        .reset_index()
    )

    yearly["anomaly_count"] = yearly["anomaly_count"].astype(int)

    yearly["anomaly_rate_pct"] = (
        yearly["anomaly_count"] / yearly["valid_sales_days"] * 100
    )

    yearly = yearly.sort_values("year")

    save_csv(yearly, "anomaly_yearly_rate.csv")

    # --------------------------------------------------
    # 5. Year-month anomaly rate
    # --------------------------------------------------

    valid_monthly = (
        valid_sales.groupby(["year", "month"]).size().rename("valid_sales_days")
    )

    anomaly_monthly = (
        anomalies.groupby(["year", "month"]).size().rename("anomaly_count")
    )

    year_month = (
        pd.concat(
            [valid_monthly, anomaly_monthly],
            axis=1,
        )
        .fillna(0)
        .reset_index()
    )

    year_month["anomaly_count"] = year_month["anomaly_count"].astype(int)

    year_month["anomaly_rate_pct"] = (
        year_month["anomaly_count"] / year_month["valid_sales_days"] * 100
    )

    year_month = year_month.sort_values(["year", "month"])

    save_csv(year_month, "anomaly_year_month_rate.csv")

    # --------------------------------------------------
    # 6. Jalali month rate across all years
    # --------------------------------------------------

    monthly = (
        year_month.groupby("month")
        .agg(
            valid_sales_days=("valid_sales_days", "sum"),
            anomaly_count=("anomaly_count", "sum"),
        )
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("month")
        .reset_index()
    )

    monthly["anomaly_rate_pct"] = (
        monthly["anomaly_count"]
        .div(monthly["valid_sales_days"].replace(0, pd.NA))
        .mul(100)
        .fillna(0)
    )

    save_csv(monthly, "anomaly_monthly_rate.csv")

    # --------------------------------------------------
    # 7. Severity summary
    # --------------------------------------------------

    severity = (
        anomalies["anomaly_severity"]
        .value_counts()
        .rename_axis("severity")
        .reset_index(name="count")
    )

    save_csv(severity, "anomaly_severity_summary.csv")

    # --------------------------------------------------
    # 8. Calendar context summary
    # --------------------------------------------------

    calendar_summary = (
        anomalies.groupby("calendar_context")
        .agg(
            anomaly_count=("anomaly_type", "size"),
            high_count=(
                "anomaly_type",
                lambda x: (x == "Unusually High").sum(),
            ),
            low_count=(
                "anomaly_type",
                lambda x: (x == "Unusually Low").sum(),
            ),
        )
        .reset_index()
        .sort_values("anomaly_count", ascending=False)
    )

    save_csv(
        calendar_summary,
        "anomaly_calendar_summary.csv",
    )

    # --------------------------------------------------
    # 9. Yearly anomaly rate chart
    # --------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        yearly["year"].astype(str),
        yearly["anomaly_rate_pct"],
        marker="o",
    )

    plt.title("Annual Sales Anomaly Rate")
    plt.xlabel("Jalali Year")
    plt.ylabel("Anomaly Rate (%)")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_rate_by_year.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------
    # 10. Monthly anomaly rate chart
    # --------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        monthly["month"],
        monthly["anomaly_rate_pct"],
        marker="o",
    )

    plt.title("Sales Anomaly Rate by Jalali Month")
    plt.xlabel("Jalali Month")
    plt.ylabel("Anomaly Rate (%)")
    plt.xticks(range(1, 13))
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_rate_by_month.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------
    # 11. Management report
    # --------------------------------------------------

    report = [
        "SALES ANOMALY RATE MANAGEMENT REPORT",
        "=" * 60,
        "",
        f"Total valid sales days: {total_valid_days:,}",
        f"Total detected anomalies: {total_anomalies:,}",
        f"Overall anomaly rate: {overall_rate:.2f}%",
        "",
        "YEARLY ANOMALY RATE",
        yearly.to_string(index=False),
        "",
        "YEAR-MONTH ANOMALY RATE",
        year_month.to_string(index=False),
        "",
        "MONTHLY ANOMALY RATE",
        monthly.to_string(index=False),
        "",
        "SEVERITY SUMMARY",
        severity.to_string(index=False),
        "",
        "CALENDAR CONTEXT SUMMARY",
        calendar_summary.to_string(index=False),
        "",
        "METHODOLOGY AND LIMITATIONS",
        "- Denominator includes recorded days with valid real sales.",
        "- Missing sales days are excluded from the denominator.",
        "- Zero-sales days are included as valid recorded days.",
        "- Monthly rates aggregate valid days across available years.",
        "- Rates measure detected anomalies, not business losses.",
        "- Calendar context does not establish causality.",
        "- Historical data coverage may differ across years and months.",
    ]

    (OUTPUT_DIR / "anomaly_management_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nYEARLY ANOMALY RATE")
    print(yearly.to_string(index=False))

    print("\nMONTHLY ANOMALY RATE")
    print(monthly.to_string(index=False))

    print("\nAnomaly rate analysis completed successfully.")


if __name__ == "__main__":
    main()
