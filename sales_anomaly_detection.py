from pathlib import Path

import numpy as np
import pandas as pd

from main import prepare_data

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

MIN_HISTORY = 5
MAX_HISTORY = 8
MAD_THRESHOLD = 3.5

SALES_COLUMN = "real_sales_thousand_toman"
DATE_COLUMN = "jalali_date"
WEEKDAY_COLUMN = "weekday"


# ============================================================
# ROBUST STATISTICS
# ============================================================


def robust_mad(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    median = np.median(values)

    return np.median(np.abs(values - median))


def robust_z_score(value, history):

    history = np.asarray(history, dtype=float)
    history = history[np.isfinite(history)]

    if len(history) < MIN_HISTORY:
        return np.nan, np.nan, np.nan

    median = np.median(history)
    mad = robust_mad(history)

    if not np.isfinite(mad) or mad == 0:
        return np.nan, median, mad

    score = 0.6745 * (value - median) / mad

    return score, median, mad


# ============================================================
# ANOMALY CLASSIFICATION
# ============================================================


def classify_calendar_context(row):

    if bool(row.get("has_holiday", False)):
        return "Official Holiday"

    if bool(row.get("has_nonholiday_event", False)):
        return "Non-Holiday Event"

    return "Regular Day"


def classify_severity(score):

    absolute_score = abs(score)

    if absolute_score >= 10:
        return "Very High"

    if absolute_score >= 6:
        return "High"

    return "Moderate"


def create_management_interpretation(row):

    direction = row["anomaly_type"]
    context = row["calendar_context"]
    severity = row["anomaly_severity"]

    if direction == "Unusually High":

        if context == "Official Holiday":
            explanation = (
                "Unusually high sales on an official holiday. "
                "Review holiday demand and product availability."
            )

        elif context == "Non-Holiday Event":
            explanation = (
                "Unusually high sales on an event day. "
                "Investigate possible event-related demand."
            )

        else:
            explanation = (
                "Unusually high sales on a regular calendar day. "
                "Review transactions, promotions and stock availability."
            )

    else:

        if context == "Official Holiday":
            explanation = (
                "Unusually low sales on an official holiday. "
                "Review store activity and holiday operating conditions."
            )

        elif context == "Non-Holiday Event":
            explanation = (
                "Unusually low sales on an event day. "
                "Check whether the event affected customer traffic."
            )

        else:
            explanation = (
                "Unusually low sales on a regular calendar day. "
                "Review customer traffic, stock and sales operations."
            )

    return f"{severity}: {explanation}"


# ============================================================
# DETECTION ENGINE
# ============================================================


def detect_sales_anomalies(df):

    required = [
        DATE_COLUMN,
        SALES_COLUMN,
        WEEKDAY_COLUMN,
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()

    data[SALES_COLUMN] = pd.to_numeric(
        data[SALES_COLUMN],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            DATE_COLUMN,
            SALES_COLUMN,
            WEEKDAY_COLUMN,
        ]
    )

    data = data.sort_values(DATE_COLUMN).reset_index(drop=True)

    results = []

    for index, row in data.iterrows():

        current_value = float(row[SALES_COLUMN])
        current_weekday = row[WEEKDAY_COLUMN]

        history = (
            data.loc[
                (data.index < index) & (data[WEEKDAY_COLUMN] == current_weekday),
                SALES_COLUMN,
            ]
            .tail(MAX_HISTORY)
            .to_numpy(dtype=float)
        )

        if len(history) < MIN_HISTORY:
            continue

        score, median, mad = robust_z_score(
            current_value,
            history,
        )

        if not np.isfinite(score):
            continue

        if abs(score) < MAD_THRESHOLD:
            continue

        result = {
            "jalali_date": row[DATE_COLUMN],
            "year": row.get("year", np.nan),
            "month": row.get("month", np.nan),
            "day": row.get("day", np.nan),
            "weekday": current_weekday,
            "actual_sales": current_value,
            "historical_median": median,
            "historical_mad": mad,
            "robust_z_score": score,
            "deviation_amount": current_value - median,
            "deviation_pct": (
                (current_value - median) / median * 100 if median != 0 else np.nan
            ),
            "anomaly_type": ("Unusually High" if score > 0 else "Unusually Low"),
            "history_count": len(history),
            "has_holiday": row.get("has_holiday", False),
            "has_nonholiday_event": row.get("has_nonholiday_event", False),
            "event_count": row.get("event_count", 0),
            "event_titles": row.get("event_titles", ""),
        }

        result["calendar_context"] = classify_calendar_context(result)

        result["anomaly_severity"] = classify_severity(score)

        result["management_interpretation"] = create_management_interpretation(result)

        results.append(result)

    anomalies = pd.DataFrame(results)

    if not anomalies.empty:

        anomalies = anomalies.sort_values(
            "robust_z_score",
            key=lambda values: values.abs(),
            ascending=False,
        ).reset_index(drop=True)

    return anomalies


# ============================================================
# MANAGEMENT SUMMARY
# ============================================================


def generate_management_summary(
    anomalies,
    total_days,
):

    lines = []

    lines.append("=" * 70)
    lines.append("SALES ANOMALY MANAGEMENT SUMMARY")
    lines.append("=" * 70)

    lines.append(f"Total valid sales days: {total_days:,}")

    lines.append(f"Detected anomalies: {len(anomalies):,}")

    anomaly_rate = len(anomalies) / total_days * 100 if total_days else 0

    lines.append(f"Anomaly rate: {anomaly_rate:.2f}%")

    lines.append("")

    if anomalies.empty:

        lines.append("No anomalies detected.")

    else:

        lines.append("ANOMALY DIRECTION")
        lines.append("-" * 70)

        direction_counts = anomalies["anomaly_type"].value_counts()

        for name, count in direction_counts.items():

            lines.append(f"{name}: {count}")

        lines.append("")
        lines.append("ANOMALY SEVERITY")
        lines.append("-" * 70)

        severity_counts = anomalies["anomaly_severity"].value_counts()

        for name, count in severity_counts.items():

            lines.append(f"{name}: {count}")

        lines.append("")
        lines.append("CALENDAR CONTEXT")
        lines.append("-" * 70)

        context_counts = anomalies["calendar_context"].value_counts()

        for name, count in context_counts.items():

            lines.append(f"{name}: {count}")

        lines.append("")
        lines.append("TOP 10 ANOMALIES")
        lines.append("-" * 70)

        for _, row in anomalies.head(10).iterrows():

            lines.append(
                f"{row['jalali_date']} | "
                f"{row['anomaly_type']} | "
                f"{row['anomaly_severity']} | "
                f"Sales: {row['actual_sales']:.2f} | "
                f"Z: {row['robust_z_score']:.2f}"
            )

            lines.append(f"Context: {row['calendar_context']}")

    lines.append("")
    lines.append("METHODOLOGY")
    lines.append("-" * 70)

    lines.append(
        "Historical comparison uses previous observations " "from the same weekday."
    )

    lines.append(f"Maximum historical observations: {MAX_HISTORY}")

    lines.append(f"Minimum historical observations: {MIN_HISTORY}")

    lines.append(f"Robust Z threshold: {MAD_THRESHOLD}")

    lines.append("Sales values are inflation-adjusted " "in thousand Toman.")

    lines.append("")
    lines.append("IMPORTANT LIMITATIONS")
    lines.append("-" * 70)

    lines.append(
        "An anomaly indicates unusual sales behavior, " "not necessarily an error."
    )

    lines.append("Calendar context is descriptive and does not " "establish causality.")

    lines.append(
        "The current model does not explicitly control "
        "for seasonality or promotions."
    )

    return "\n".join(lines)


# ============================================================
# MAIN PIPELINE
# ============================================================


def run_sales_anomaly_detection():

    print("\n" + "=" * 70)
    print("SALES ANOMALY DETECTION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading prepared sales data...")

    df, calendar = prepare_data()

    print(f"\nLoaded rows: {len(df):,}")

    anomalies = detect_sales_anomalies(df)

    valid_days = int(
        pd.to_numeric(
            df[SALES_COLUMN],
            errors="coerce",
        )
        .notna()
        .sum()
    )

    csv_path = OUTPUT_DIR / "sales_anomalies.csv"

    anomalies.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = generate_management_summary(
        anomalies,
        valid_days,
    )

    report_path = OUTPUT_DIR / "sales_anomaly_report.txt"

    report_path.write_text(
        summary,
        encoding="utf-8",
    )

    print("\n" + summary)

    print("\nOUTPUT FILES")

    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")

    print("\nSales anomaly detection completed successfully.")


if __name__ == "__main__":
    run_sales_anomaly_detection()
