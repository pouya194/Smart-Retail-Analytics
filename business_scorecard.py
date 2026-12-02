from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MONTHLY_FILE = OUTPUT_DIR / "monthly_history.csv"
METRICS_FILE = OUTPUT_DIR / "monthly_backtest_metrics.csv"

SCORECARD_FILE = OUTPUT_DIR / "business_performance_scorecard.csv"
REPORT_FILE = OUTPUT_DIR / "business_performance_report.txt"


# ============================================================
# SCORING FUNCTIONS
# ============================================================


def _growth_score(growth):

    if growth is None:
        return None

    if growth >= 10:
        return 100
    elif growth >= 5:
        return 90
    elif growth >= 0:
        return 80
    elif growth >= -5:
        return 65
    elif growth >= -10:
        return 45
    else:
        return 20


def _stability_score(cv):

    if cv is None:
        return None

    if cv <= 0.15:
        return 100
    elif cv <= 0.25:
        return 85
    elif cv <= 0.35:
        return 70
    elif cv <= 0.50:
        return 50
    else:
        return 25


def _forecast_score(smape):

    if smape is None:
        return None

    if smape <= 10:
        return 100
    elif smape <= 15:
        return 85
    elif smape <= 20:
        return 70
    elif smape <= 30:
        return 50
    else:
        return 25


def _quality_score(ratio):

    if ratio is None:
        return None

    if ratio >= 0.98:
        return 100
    elif ratio >= 0.95:
        return 90
    elif ratio >= 0.90:
        return 75
    elif ratio >= 0.80:
        return 55
    else:
        return 25


def _risk_score(growth):

    if growth is None:
        return None

    if growth >= 5:
        return 100
    elif growth >= 0:
        return 80
    elif growth >= -5:
        return 60
    elif growth >= -10:
        return 40
    else:
        return 20


# ============================================================
# DATA LOADING
# ============================================================


def _load_monthly_data(file_path=MONTHLY_FILE):

    if not MONTHLY_FILE.exists():
        raise FileNotFoundError(f"Monthly history file not found: {MONTHLY_FILE}")

    df = pd.read_csv(
        MONTHLY_FILE,
        encoding="utf-8-sig",
    )

    required = [
        "year",
        "month",
        "real_sales_monthly",
        "is_complete",
        "expected_days",
        "valid_sales_days",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric_columns = [
        "year",
        "month",
        "real_sales_monthly",
        "expected_days",
        "valid_sales_days",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df.dropna(subset=["year", "month"]).copy()

    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)

    df["is_complete"] = (
        df["is_complete"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    )

    df = df.sort_values(["year", "month"]).reset_index(drop=True)

    return df


# ============================================================
# FORECAST METRICS
# ============================================================


def _load_forecast_metrics(file_path=METRICS_FILE):

    file_path = Path(file_path)

    if not file_path.exists():
        return None, None

    metrics = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
    )

    if metrics.empty:
        return None, None

    smape_column = next(
        (
            col
            for col in metrics.columns
            if col.lower()
            in [
                "smape_pct",
                "smape",
            ]
        ),
        None,
    )

    model_column = next(
        (
            col
            for col in metrics.columns
            if col.lower()
            in [
                "model",
                "model_name",
            ]
        ),
        None,
    )

    if smape_column is None:
        return None, None

    metrics[smape_column] = pd.to_numeric(
        metrics[smape_column],
        errors="coerce",
    )

    metrics = metrics.dropna(subset=[smape_column])

    if metrics.empty:
        return None, None

    best_row = metrics.loc[metrics[smape_column].idxmin()]

    best_smape = float(best_row[smape_column])

    best_model = (
        str(best_row[model_column])
        if model_column is not None
        else "Best available model"
    )

    return best_model, best_smape


# ============================================================
# SALES PERFORMANCE
# ============================================================


def _calculate_sales_performance(complete):

    latest = complete.iloc[-1]

    year = int(latest["year"])
    month = int(latest["month"])

    latest_sales = float(latest["real_sales_monthly"])

    previous_year = complete[
        (complete["year"] == year - 1) & (complete["month"] == month)
    ]

    if not previous_year.empty:

        reference_sales = float(previous_year.iloc[-1]["real_sales_monthly"])

        growth = (latest_sales / reference_sales - 1) * 100

        comparison = "Year-over-year"

    else:

        previous_month = complete.iloc[-2]

        reference_sales = float(previous_month["real_sales_monthly"])

        growth = (latest_sales / reference_sales - 1) * 100

        comparison = "Month-over-month fallback"

    return {
        "score": _growth_score(growth),
        "growth": growth,
        "comparison": comparison,
        "latest_sales": latest_sales,
        "year": year,
        "month": month,
    }


# ============================================================
# SEASONALLY ADJUSTED SALES STABILITY
# ============================================================


def _calculate_seasonal_stability(complete):

    latest_year = int(complete.iloc[-1]["year"])

    # Use earlier years to estimate normal monthly patterns.
    historical = complete[complete["year"] < latest_year].copy()

    if historical.empty:
        return None, None

    seasonal_baseline = historical.groupby("month")["real_sales_monthly"].median()

    # Use the latest 12 complete months.
    recent = complete.tail(12).copy()

    recent["seasonal_baseline"] = recent["month"].map(seasonal_baseline)

    recent = recent.dropna(subset=["seasonal_baseline"])

    recent = recent[recent["seasonal_baseline"] > 0]

    if len(recent) < 6:
        return None, None

    # Ratio to the historical median for that calendar month.
    recent["seasonally_adjusted_index"] = (
        recent["real_sales_monthly"] / recent["seasonal_baseline"]
    )

    adjusted_mean = recent["seasonally_adjusted_index"].mean()

    adjusted_std = recent["seasonally_adjusted_index"].std(ddof=1)

    if adjusted_mean <= 0:
        return None, None

    cv = adjusted_std / adjusted_mean

    return _stability_score(cv), cv


# ============================================================
# YEAR-OVER-YEAR BUSINESS RISK
# ============================================================


def _calculate_business_risk(complete):

    recent = complete.tail(3).copy()

    if len(recent) < 3:
        return None, None, "Insufficient data"

    latest_year = int(recent.iloc[-1]["year"])

    previous_year = complete[complete["year"] == latest_year - 1]

    # Match the exact same calendar months.
    comparison = recent.merge(
        previous_year[["month", "real_sales_monthly"]],
        on="month",
        how="inner",
        suffixes=("_current", "_previous"),
    )

    if len(comparison) == 3:

        current_avg = comparison["real_sales_monthly_current"].mean()

        previous_avg = comparison["real_sales_monthly_previous"].mean()

        method = "Same 3 calendar months, year-over-year"

    else:

        # Fallback only when exact seasonal comparison is unavailable.
        if len(complete) < 6:
            return None, None, "Insufficient comparison data"

        previous_3 = complete.iloc[-6:-3]

        current_avg = recent["real_sales_monthly"].mean()

        previous_avg = previous_3["real_sales_monthly"].mean()

        method = "Previous 3 complete months (fallback)"

    if previous_avg <= 0:
        return None, None, method

    growth = (current_avg / previous_avg - 1) * 100

    return _risk_score(growth), growth, method


# ============================================================
# DATA QUALITY
# ============================================================


def _calculate_data_quality(monthly):

    # Include incomplete months in the quality calculation.
    recent = monthly.tail(12).copy()

    recent = recent.dropna(
        subset=[
            "expected_days",
            "valid_sales_days",
        ]
    )

    recent = recent[recent["expected_days"] > 0]

    if recent.empty:
        return None, None

    expected = recent["expected_days"].sum()

    valid = recent["valid_sales_days"].sum()

    if expected <= 0:
        return None, None

    ratio = min(
        max(valid / expected, 0),
        1,
    )

    return _quality_score(ratio), ratio


# ============================================================
# MAIN SCORECARD
# ============================================================


def generate_business_scorecard(
    output_dir=OUTPUT_DIR,
):

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 65)
    print("BUSINESS PERFORMANCE SCORECARD")
    print("=" * 65)

    monthly = _load_monthly_data(output_dir / MONTHLY_FILE.name)

    complete = monthly[
        monthly["is_complete"]
        & monthly["real_sales_monthly"].notna()
        & (monthly["real_sales_monthly"] > 0)
    ].copy()

    complete = complete.sort_values(["year", "month"]).reset_index(drop=True)

    if len(complete) < 6:
        raise ValueError("At least 6 complete months are required.")

    # --------------------------------------------------------
    # 1. Sales performance
    # --------------------------------------------------------

    sales = _calculate_sales_performance(complete)

    # --------------------------------------------------------
    # 2. Seasonal stability
    # --------------------------------------------------------

    stability_score, stability_cv = _calculate_seasonal_stability(complete)

    # --------------------------------------------------------
    # 3. Forecast reliability
    # --------------------------------------------------------

    best_model, best_smape = _load_forecast_metrics(output_dir / METRICS_FILE.name)

    forecast_score = _forecast_score(best_smape)

    # --------------------------------------------------------
    # 4. Data quality
    # --------------------------------------------------------

    quality_score, quality_ratio = _calculate_data_quality(monthly)

    # --------------------------------------------------------
    # 5. Business risk
    # --------------------------------------------------------

    risk_score, risk_growth, risk_method = _calculate_business_risk(complete)

    # --------------------------------------------------------
    # Build components
    # --------------------------------------------------------

    components = [
        {
            "metric": "Sales Performance",
            "score": sales["score"],
            "weight": 30,
            "evidence": (f"{sales['comparison']}: " f"{sales['growth']:+.2f}%"),
        },
        {
            "metric": "Seasonally Adjusted Stability",
            "score": stability_score,
            "weight": 20,
            "evidence": (
                f"Adjusted coefficient of variation: " f"{stability_cv:.3f}"
                if stability_cv is not None
                else "Insufficient seasonal history"
            ),
        },
        {
            "metric": "Forecast Reliability",
            "score": forecast_score,
            "weight": 20,
            "evidence": (
                f"Best model: {best_model}; " f"sMAPE: {best_smape:.2f}%"
                if best_smape is not None
                else "Forecast metrics unavailable"
            ),
        },
        {
            "metric": "Data Quality",
            "score": quality_score,
            "weight": 20,
            "evidence": (
                f"Valid days / expected days: " f"{quality_ratio * 100:.2f}%"
                if quality_ratio is not None
                else "Data quality unavailable"
            ),
        },
        {
            "metric": "Business Risk",
            "score": risk_score,
            "weight": 10,
            "evidence": (
                f"{risk_method}: {risk_growth:+.2f}%"
                if risk_growth is not None
                else "Risk comparison unavailable"
            ),
        },
    ]

    # --------------------------------------------------------
    # Weighted score
    # --------------------------------------------------------

    available = [item for item in components if item["score"] is not None]

    available_weight = sum(item["weight"] for item in available)

    if available_weight == 0:
        raise ValueError("No scorecard components available.")

    weighted_total = sum(item["score"] * item["weight"] for item in available)

    overall_score = weighted_total / available_weight

    for item in components:

        item["weighted_points"] = (
            item["score"] * item["weight"] / available_weight
            if item["score"] is not None
            else None
        )

    if overall_score >= 80:
        performance_level = "Strong"
    elif overall_score >= 60:
        performance_level = "Moderate"
    else:
        performance_level = "Needs Attention"

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    scorecard = pd.DataFrame(components)

    scorecard.to_csv(
        output_dir / SCORECARD_FILE.name,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Generate report
    # --------------------------------------------------------

    report = [
        "=" * 65,
        "BUSINESS PERFORMANCE SCORECARD",
        "=" * 65,
        "",
        (f"Latest complete month: " f"{sales['year']}/{sales['month']:02d}"),
        (f"Latest real monthly sales: " f"{sales['latest_sales']:,.2f}"),
        "",
        f"Overall score: {overall_score:.2f}/100",
        f"Performance level: {performance_level}",
        f"Score coverage: {available_weight}%",
        "",
        "COMPONENT DETAILS",
        "-" * 65,
    ]

    for item in components:

        score_text = f"{item['score']:.1f}/100" if item["score"] is not None else "N/A"

        report.extend(
            [
                "",
                item["metric"],
                f"Score: {score_text}",
                f"Weight: {item['weight']}%",
                f"Evidence: {item['evidence']}",
            ]
        )

    report.extend(
        [
            "",
            "DATA QUALITY NOTES",
            "-" * 65,
            "Data quality includes incomplete months.",
            "Only complete months are used for sales performance.",
            "",
            "SEASONALITY NOTES",
            "-" * 65,
            "Stability is calculated using historical monthly medians.",
            "Business risk compares the latest 3 months with the",
            "same calendar months in the previous year when possible.",
            "",
            "LIMITATIONS",
            "-" * 65,
            "This scorecard is a management indicator, not a causal",
            "assessment of business performance.",
            "",
            "Forecast accuracy is based on historical backtesting.",
            "It does not guarantee future forecast accuracy.",
            "",
            "Product-level sales, inventory, customer traffic,",
            "and profit margin are not included.",
            "",
            "=" * 65,
        ]
    )

    with open(
        output_dir / REPORT_FILE.name,
        "w",
        encoding="utf-8",
    ) as file:
        file.write("\n".join(report))

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print("\nScorecard generated successfully.")

    print(f"Latest complete month: " f"{sales['year']}/{sales['month']:02d}")

    print(f"Overall score: {overall_score:.2f}/100")

    print(f"Performance level: {performance_level}")

    print(f"Score coverage: {available_weight}%")

    print(f"Saved: {SCORECARD_FILE.name}")

    print(f"Saved: {REPORT_FILE.name}")

    return scorecard


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    generate_business_scorecard()
