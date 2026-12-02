from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# BUSINESS RECOMMENDATIONS ENGINE
# ============================================================


def generate_business_recommendations(output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "monthly_history.csv"

    recommendations_path = output_dir / "business_recommendations.csv"

    report_path = output_dir / "business_recommendations_report.txt"

    print("\n" + "=" * 65)
    print("BUSINESS RECOMMENDATIONS ENGINE")
    print("=" * 65)

    if not history_path.exists():
        raise FileNotFoundError(f"Monthly history file not found: {history_path}")

    df = pd.read_csv(
        history_path,
        encoding="utf-8-sig",
    )

    required_columns = [
        "year",
        "month",
        "month_key",
        "real_sales_monthly",
        "is_complete",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Monthly history is missing columns: {missing}")

    # --------------------------------------------------------
    # 1. Prepare and validate data
    # --------------------------------------------------------

    for col in [
        "year",
        "month",
        "month_key",
        "real_sales_monthly",
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    complete_values = df["is_complete"].astype(str).str.strip().str.lower()

    df["is_complete"] = complete_values.isin(["true", "1", "yes"])

    df = df.dropna(
        subset=[
            "year",
            "month",
            "month_key",
            "real_sales_monthly",
        ]
    ).copy()

    df = df[df["is_complete"] & (df["real_sales_monthly"] > 0)].copy()

    df = df.sort_values("month_key").reset_index(drop=True)

    if len(df) < 6:
        raise ValueError(
            "At least 6 complete months are required " "for business recommendations."
        )

    # --------------------------------------------------------
    # 2. Calculate business indicators
    # --------------------------------------------------------

    df["previous_month_sales"] = df["real_sales_monthly"].shift(1)

    df["monthly_change_pct"] = (
        (df["real_sales_monthly"] - df["previous_month_sales"])
        / df["previous_month_sales"].abs()
        * 100
    )

    df["recent_3m_average"] = df["real_sales_monthly"].rolling(3).mean()

    df["previous_3m_average"] = df["real_sales_monthly"].shift(3).rolling(3).mean()

    df["three_month_change_pct"] = (
        (df["recent_3m_average"] - df["previous_3m_average"])
        / df["previous_3m_average"].abs()
        * 100
    )

    # Same-month comparison with previous year
    seasonal_lookup = df.set_index(["year", "month"])["real_sales_monthly"]

    df["same_month_last_year"] = [
        seasonal_lookup.get(
            (int(year) - 1, int(month)),
            np.nan,
        )
        for year, month in zip(
            df["year"],
            df["month"],
        )
    ]

    df["year_over_year_change_pct"] = (
        (df["real_sales_monthly"] - df["same_month_last_year"])
        / df["same_month_last_year"].abs()
        * 100
    )

    median_sales = df["real_sales_monthly"].median()

    # --------------------------------------------------------
    # 3. Generate recommendations
    # --------------------------------------------------------

    recommendations = []

    def add_recommendation(
        category,
        priority,
        title,
        evidence,
        action,
    ):
        recommendations.append(
            {
                "category": category,
                "priority": priority,
                "title": title,
                "evidence": evidence,
                "recommended_action": action,
            }
        )

    latest = df.iloc[-1]

    # Latest month comparison
    if pd.notna(latest["monthly_change_pct"]) and len(df) >= 2:

        change = float(latest["monthly_change_pct"])

        if change <= -10:
            add_recommendation(
                "Sales decline",
                "High",
                "Significant monthly sales decline",
                f"Sales declined by {abs(change):.2f}% "
                "compared with the previous complete month.",
                "Review customer traffic, product availability, "
                "pricing and promotional activity.",
            )

        elif change < 0:
            add_recommendation(
                "Sales decline",
                "Medium",
                "Monthly sales decreased",
                f"Sales declined by {abs(change):.2f}%.",
                "Monitor sales during the next month and "
                "identify products with weaker demand.",
            )

        elif change >= 10:
            add_recommendation(
                "Sales growth",
                "High",
                "Strong monthly sales growth",
                f"Sales increased by {change:.2f}%.",
                "Identify the products and sales activities "
                "behind the growth and check inventory capacity.",
            )

        else:
            add_recommendation(
                "Sales performance",
                "Low",
                "Moderate monthly sales movement",
                f"Monthly sales changed by {change:.2f}%.",
                "Continue monitoring sales and compare "
                "performance with the same month last year.",
            )

    # Recent three-month trend
    recent_change = latest["three_month_change_pct"]

    if pd.notna(recent_change):

        recent_change = float(recent_change)

        if recent_change <= -20:
            add_recommendation(
                "Sales trend",
                "High",
                "Persistent decline in recent sales",
                f"Recent three-month average decreased by "
                f"{abs(recent_change):.2f}% compared with "
                "the preceding three months.",
                "Investigate the causes of the decline before "
                "increasing inventory or operating expenses.",
            )

        elif recent_change >= 20:
            add_recommendation(
                "Sales trend",
                "High",
                "Strong recent sales momentum",
                f"Recent three-month average increased by " f"{recent_change:.2f}%.",
                "Review inventory levels and ensure that "
                "popular products remain available.",
            )

    # Historical best and weak months
    best_row = df.loc[df["real_sales_monthly"].idxmax()]

    weakest_row = df.loc[df["real_sales_monthly"].idxmin()]

    add_recommendation(
        "Seasonality",
        "Medium",
        "Historical strongest sales month",
        f"Best recorded complete month: "
        f"{int(best_row['year'])}/{int(best_row['month']):02d}, "
        f"with sales of "
        f"{best_row['real_sales_monthly']:,.2f} "
        "thousand toman.",
        "Review the products, promotions and customer "
        "behavior during this period when planning future campaigns.",
    )

    add_recommendation(
        "Seasonality",
        "Medium",
        "Historical weakest sales month",
        f"Weakest recorded complete month: "
        f"{int(weakest_row['year'])}/{int(weakest_row['month']):02d}, "
        f"with sales of "
        f"{weakest_row['real_sales_monthly']:,.2f} "
        "thousand toman.",
        "Plan targeted promotions and control inventory "
        "carefully during historically weaker periods.",
    )

    # Sales below historical median
    below_median = df[df["real_sales_monthly"] < median_sales]

    if len(below_median) >= 3:

        add_recommendation(
            "Sales performance",
            "Medium",
            "Several months below historical median",
            f"{len(below_median)} complete months out of "
            f"{len(df)} were below the historical median "
            f"of {median_sales:,.2f} thousand toman.",
            "Identify recurring weak periods and evaluate "
            "whether targeted marketing or product changes "
            "could improve performance.",
        )

    # Year-over-year comparison
    if pd.notna(latest["year_over_year_change_pct"]):

        yoy_change = float(latest["year_over_year_change_pct"])

        if yoy_change <= -10:
            add_recommendation(
                "Year-over-year performance",
                "High",
                "Sales below the same month last year",
                f"Sales are down by {abs(yoy_change):.2f}% "
                "compared with the same month last year.",
                "Review changes in customer demand, pricing, "
                "product mix and competitive conditions.",
            )

        elif yoy_change >= 10:
            add_recommendation(
                "Year-over-year performance",
                "Medium",
                "Positive year-over-year sales growth",
                f"Sales are up by {yoy_change:.2f}% "
                "compared with the same month last year.",
                "Identify the drivers of growth and evaluate "
                "whether they can be repeated.",
            )

    # --------------------------------------------------------
    # 4. Data quality warning
    # --------------------------------------------------------

    if "expected_days" in df.columns:
        expected = pd.to_numeric(
            df["expected_days"],
            errors="coerce",
        )

        if "valid_sales_days" in df.columns:
            valid_days = pd.to_numeric(
                df["valid_sales_days"],
                errors="coerce",
            )

        elif "recorded_days" in df.columns:
            valid_days = pd.to_numeric(
                df["recorded_days"],
                errors="coerce",
            )

        else:
            valid_days = pd.Series(
                np.nan,
                index=df.index,
            )

        incomplete_history = pd.read_csv(
            history_path,
            encoding="utf-8-sig",
        )

        if "is_complete" in incomplete_history.columns:
            incomplete_flags = (
                incomplete_history["is_complete"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(["true", "1", "yes"])
            )

            incomplete_rows = incomplete_history[~incomplete_flags]

            if not incomplete_rows.empty:
                add_recommendation(
                    "Data quality",
                    "High",
                    "Incomplete monthly records detected",
                    f"{len(incomplete_rows)} months in the "
                    "historical dataset are marked incomplete.",
                    "Do not interpret incomplete months as "
                    "zero-sales months. Complete data collection "
                    "before using them in business comparisons.",
                )

    # --------------------------------------------------------
    # 5. Save recommendation results
    # --------------------------------------------------------

    result = pd.DataFrame(recommendations)

    result.to_csv(
        recommendations_path,
        index=False,
        encoding="utf-8-sig",
    )

    report_lines = [
        "BUSINESS RECOMMENDATIONS REPORT",
        "=" * 60,
        "",
        f"Complete months analyzed: {len(df)}",
        f"Historical median monthly sales: " f"{median_sales:,.2f} thousand toman",
        "",
    ]

    for index, item in enumerate(
        recommendations,
        start=1,
    ):
        report_lines.extend(
            [
                f"{index}. {item['title']}",
                f"Priority: {item['priority']}",
                f"Category: {item['category']}",
                f"Evidence: {item['evidence']}",
                f"Recommended action: {item['recommended_action']}",
                "",
            ]
        )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8-sig",
    )

    print(f"\nRecommendations generated: {len(result)}")

    print(f"CSV saved: {recommendations_path}")
    print(f"Report saved: {report_path}")

    print("\nBUSINESS RECOMMENDATIONS COMPLETED")

    return result
