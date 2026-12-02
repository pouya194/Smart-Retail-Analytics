from pathlib import Path
import warnings

import jdatetime
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

FORECAST_HORIZON = 24

MIN_TRAIN_MONTHS = 24
SARIMA_MIN_TRAIN_MONTHS = 36

MIN_BACKTEST_FOLDS = 3
MAX_BACKTEST_FOLDS = 12

TARGET_COLUMN = "real_sales_thousand_toman"

MONTH_NAMES_FA = [
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
]


# ============================================================
# JALALI DATE HELPERS
# ============================================================


def _next_month(year, month):
    if month == 12:
        return year + 1, 1

    return year, month + 1


def _previous_month(year, month):
    if month == 1:
        return year - 1, 12

    return year, month - 1


def _month_key(year, month):
    return int(year) * 100 + int(month)


def _expected_days(year, month):
    """
    Return the actual number of days in a Jalali month.
    Esfand has 29 days normally and 30 days in leap years.
    """

    if month < 1 or month > 12:
        raise ValueError(f"Invalid Jalali month: {month}")

    if month != 12:
        return jdatetime.j_days_in_month[month - 1]

    try:
        jdatetime.date(year, 12, 30)
        return 30
    except ValueError:
        return 29


def _month_label(year, month):
    return f"{MONTH_NAMES_FA[month - 1]} {year}"


def _month_range(start_year, start_month, end_year, end_month):
    current_year = start_year
    current_month = start_month

    while (current_year, current_month) <= (end_year, end_month):
        yield current_year, current_month

        current_year, current_month = _next_month(
            current_year,
            current_month,
        )


# ============================================================
# DATA VALIDATION AND MONTHLY AGGREGATION
# ============================================================


def build_monthly_dataset(df):
    """
    Build a monthly dataset from daily real sales.

    A month is complete only if:
    - Every calendar day is present.
    - Every day's real sales value is available.
    - No negative sales value exists.

    Zero sales is valid.
    """

    required_columns = {
        "year",
        "month",
        "day",
        TARGET_COLUMN,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    daily = df[["year", "month", "day", TARGET_COLUMN]].copy()

    for column in ["year", "month", "day"]:
        daily[column] = pd.to_numeric(
            daily[column],
            errors="raise",
        ).astype(int)

    daily[TARGET_COLUMN] = pd.to_numeric(
        daily[TARGET_COLUMN],
        errors="coerce",
    )

    if daily.empty:
        raise ValueError("Daily sales dataset is empty.")

    # Validate Jalali dates.
    for row in daily.itertuples(index=False):
        try:
            jdatetime.date(
                int(row.year),
                int(row.month),
                int(row.day),
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid Jalali date: " f"{row.year}/{row.month}/{row.day}"
            ) from exc

    # Reject duplicate daily observations.
    duplicate_mask = daily.duplicated(
        subset=["year", "month", "day"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = daily.loc[
            duplicate_mask,
            ["year", "month", "day"],
        ]

        raise ValueError(
            "Duplicate daily dates detected:\n" f"{duplicates.to_string(index=False)}"
        )

    # Negative sales are not accepted for forecasting.
    negative_mask = daily[TARGET_COLUMN] < 0

    if negative_mask.any():
        negative_rows = daily.loc[
            negative_mask,
            ["year", "month", "day", TARGET_COLUMN],
        ]

        raise ValueError(
            "Negative real sales values detected. "
            "Please investigate the source data before forecasting.\n"
            f"{negative_rows.to_string(index=False)}"
        )

    daily["_date"] = list(
        zip(
            daily["year"],
            daily["month"],
            daily["day"],
        )
    )

    daily_by_month = {}

    for (year, month), group in daily.groupby(
        ["year", "month"],
        sort=True,
    ):
        daily_by_month[(int(year), int(month))] = group

    first_year = int(daily["year"].min())
    first_month = int(
        daily.loc[
            daily["year"] == first_year,
            "month",
        ].min()
    )

    last_year = int(daily["year"].max())
    last_month = int(
        daily.loc[
            daily["year"] == last_year,
            "month",
        ].max()
    )

    records = []

    for year, month in _month_range(
        first_year,
        first_month,
        last_year,
        last_month,
    ):
        expected_days = _expected_days(year, month)

        group = daily_by_month.get(
            (year, month),
            pd.DataFrame(
                columns=[
                    "year",
                    "month",
                    "day",
                    TARGET_COLUMN,
                    "_date",
                ]
            ),
        )

        observed_days = set(group["day"].astype(int).tolist())

        expected_day_numbers = set(range(1, expected_days + 1))

        missing_dates = sorted(expected_day_numbers - observed_days)

        recorded_days = len(observed_days)

        valid_sales_count = int(group[TARGET_COLUMN].notna().sum())

        complete = (
            recorded_days == expected_days
            and not missing_dates
            and valid_sales_count == expected_days
        )

        monthly_total = float(group[TARGET_COLUMN].sum()) if complete else np.nan

        records.append(
            {
                "year": year,
                "month": month,
                "month_key": _month_key(year, month),
                "month_label": _month_label(year, month),
                "expected_days": expected_days,
                "recorded_days": recorded_days,
                "valid_sales_days": valid_sales_count,
                "missing_days": expected_days - recorded_days,
                "missing_sales_days": (recorded_days - valid_sales_count),
                "is_complete": complete,
                "real_sales_monthly": monthly_total,
            }
        )

    monthly = pd.DataFrame(records)

    return monthly


# ============================================================
# SELECT LATEST CONTIGUOUS COMPLETE SERIES
# ============================================================


def select_contiguous_complete_series(monthly):
    """
    Select the latest uninterrupted sequence of complete months.

    Incomplete months are never filled or interpolated.
    """

    monthly = monthly.sort_values("month_key").reset_index(drop=True)

    complete_positions = monthly.index[monthly["is_complete"]].tolist()

    if not complete_positions:
        raise ValueError("No complete months are available for forecasting.")

    latest_position = complete_positions[-1]

    selected_positions = [latest_position]

    current_position = latest_position

    while current_position > 0:
        previous_position = current_position - 1

        previous_row = monthly.iloc[previous_position]
        current_row = monthly.iloc[current_position]

        if not bool(previous_row["is_complete"]):
            break

        expected_previous = _next_month(
            int(previous_row["year"]),
            int(previous_row["month"]),
        )

        actual_current = (
            int(current_row["year"]),
            int(current_row["month"]),
        )

        if expected_previous != actual_current:
            break

        selected_positions.append(previous_position)

        current_position = previous_position

    selected = monthly.iloc[sorted(selected_positions)].copy()

    selected = selected.reset_index(drop=True)

    if len(selected) < MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS:
        raise ValueError(
            "Not enough consecutive complete months.\n"
            f"Available months: {len(selected)}\n"
            f"Required minimum: "
            f"{MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS}\n"
            "Monthly forecasting has been stopped. "
            "Incomplete months must not be artificially filled."
        )

    series = selected["real_sales_monthly"].astype(float).reset_index(drop=True)

    if series.isna().any():
        raise ValueError("Missing values detected in the selected monthly series.")

    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Non-finite values detected in the monthly series.")

    if (series < 0).any():
        raise ValueError("Negative monthly sales values detected.")

    return selected, series


# ============================================================
# FORECASTING MODELS
# ============================================================


def seasonal_naive_forecast(train, horizon=1):
    """
    Repeat the corresponding month from the previous year.
    """

    values = np.asarray(train, dtype=float)

    if len(values) < 12:
        raise ValueError("Seasonal Naive requires at least 12 observations.")

    last_season = values[-12:]

    return np.resize(
        last_season,
        horizon,
    )


def ets_forecast(train, horizon=1):
    """
    ETS with additive damped trend and additive seasonality.
    """

    values = np.asarray(train, dtype=float)

    if len(values) < 24:
        raise ValueError("ETS requires at least 24 observations.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = ExponentialSmoothing(
            values,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        )

        fitted = model.fit(
            optimized=True,
            use_brute=True,
        )

        forecast = fitted.forecast(horizon)

    return np.asarray(
        forecast,
        dtype=float,
    )


def sarima_forecast(train, horizon=1):
    """
    Fixed SARIMA model.

    Order:
        (1, 1, 1) x (1, 1, 1, 12)
    """

    values = np.asarray(train, dtype=float)

    if len(values) < SARIMA_MIN_TRAIN_MONTHS:
        raise ValueError(
            f"SARIMA requires at least " f"{SARIMA_MIN_TRAIN_MONTHS} observations."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            values,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        fitted = model.fit(
            disp=False,
            maxiter=300,
        )

        forecast = fitted.forecast(steps=horizon)

    return np.asarray(
        forecast,
        dtype=float,
    )


MODEL_FUNCTIONS = {
    "SeasonalNaive": seasonal_naive_forecast,
    "ETS": ets_forecast,
    "SARIMA": sarima_forecast,
}


# ============================================================
# METRICS
# ============================================================


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = float(np.mean(np.abs(errors)))

    rmse = float(np.sqrt(np.mean(errors**2)))

    denominator = (np.abs(actual) + np.abs(predicted)) / 2

    smape_values = np.divide(
        np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0,
    )

    smape = float(np.mean(smape_values) * 100)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE_pct": smape,
    }


# ============================================================
# BACKTESTING
# ============================================================


def run_monthly_backtesting(series):
    """
    Expanding-window, one-step-ahead backtesting.

    All eligible models are evaluated on exactly the same
    test months.

    A model is eligible only if it successfully predicts
    every selected test month.
    """

    values = np.asarray(
        series,
        dtype=float,
    )

    n = len(values)

    if n < MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS:
        raise ValueError("Insufficient data for monthly backtesting.")

    # SARIMA joins the competition only if every test fold
    # can have at least 36 training observations.
    use_sarima = n >= (SARIMA_MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS)

    if use_sarima:
        minimum_training = SARIMA_MIN_TRAIN_MONTHS
        candidate_models = [
            "SeasonalNaive",
            "ETS",
            "SARIMA",
        ]
    else:
        minimum_training = MIN_TRAIN_MONTHS
        candidate_models = [
            "SeasonalNaive",
            "ETS",
        ]

    test_count = min(
        MAX_BACKTEST_FOLDS,
        n - minimum_training,
    )

    if test_count < MIN_BACKTEST_FOLDS:
        raise ValueError("At least three backtesting folds are required.")

    test_positions = list(range(n - test_count, n))

    print("\n========== MONTHLY BACKTESTING ==========")

    print(f"Available months: {n}")
    print(f"Test folds: {test_count}")
    print(f"Candidate models: {candidate_models}")

    predictions = []
    metrics_records = []
    successful_models = []

    for model_name in candidate_models:
        model_function = MODEL_FUNCTIONS[model_name]

        model_predictions = []
        model_failed = False

        print(f"\nTesting model: {model_name}")

        for position in test_positions:
            train = values[:position]
            actual = float(values[position])

            try:
                forecast = model_function(
                    train,
                    horizon=1,
                )

                predicted = float(forecast[0])

                if not np.isfinite(predicted):
                    raise ValueError("Model produced a non-finite forecast.")

                if predicted < 0:
                    predicted = 0.0

                model_predictions.append(
                    {
                        "model": model_name,
                        "test_position": position,
                        "actual": actual,
                        "predicted": predicted,
                        "error": actual - predicted,
                    }
                )

            except Exception as exc:
                model_failed = True

                print(f"  Fold {position}: FAILED - {exc}")

                break

        # Do not compare models on different test months.
        if model_failed or len(model_predictions) != test_count:
            print(
                f"Model {model_name} excluded: "
                "not successful on every common test fold."
            )
            continue

        successful_models.append(model_name)

        predictions.extend(model_predictions)

        actual_values = [item["actual"] for item in model_predictions]

        predicted_values = [item["predicted"] for item in model_predictions]

        metrics = calculate_metrics(
            actual_values,
            predicted_values,
        )

        metrics_records.append(
            {
                "model": model_name,
                "folds": test_count,
                **metrics,
            }
        )

        print(
            f"  MAE: {metrics['MAE']:.2f} | "
            f"RMSE: {metrics['RMSE']:.2f} | "
            f"sMAPE: {metrics['sMAPE_pct']:.2f}%"
        )

    if not successful_models:
        raise RuntimeError("No model completed all common backtesting folds.")

    if not metrics_records:
        raise RuntimeError("No valid backtesting metrics were generated.")

    metrics_df = (
        pd.DataFrame(metrics_records)
        .sort_values(["MAE", "RMSE"])
        .reset_index(drop=True)
    )

    predictions_df = pd.DataFrame(predictions)

    if metrics_df.iloc[0]["folds"] < MIN_BACKTEST_FOLDS:
        raise RuntimeError("The winning model does not have enough test folds.")

    selected_model = str(metrics_df.iloc[0]["model"])

    print("\n========== MODEL SELECTION ==========")
    print(f"Selected model: {selected_model}")

    return (
        metrics_df,
        predictions_df,
        selected_model,
    )


# ============================================================
# FUTURE JALALI MONTHS
# ============================================================


def build_future_months(
    last_year,
    last_month,
    horizon=FORECAST_HORIZON,
):
    records = []

    year = int(last_year)
    month = int(last_month)

    for _ in range(horizon):
        year, month = _next_month(
            year,
            month,
        )

        records.append(
            {
                "year": year,
                "month": month,
                "month_key": _month_key(year, month),
                "month_label": _month_label(year, month),
                "expected_days": _expected_days(year, month),
            }
        )

    return pd.DataFrame(records)


# ============================================================
# FINAL 24-MONTH FORECAST
# ============================================================


def create_monthly_forecast(
    series,
    selected_monthly,
    selected_model,
    backtest_predictions,
    horizon=FORECAST_HORIZON,
):
    values = np.asarray(
        series,
        dtype=float,
    )

    model_function = MODEL_FUNCTIONS[selected_model]

    forecast_values = model_function(
        values,
        horizon=horizon,
    )

    forecast_values = np.asarray(
        forecast_values,
        dtype=float,
    )

    forecast_values = np.maximum(
        forecast_values,
        0,
    )

    if len(forecast_values) != horizon:
        raise RuntimeError("The selected model returned an unexpected forecast length.")

    # Approximate uncertainty based on common backtest residuals.
    model_errors = backtest_predictions.loc[
        backtest_predictions["model"] == selected_model,
        "error",
    ].to_numpy(dtype=float)

    if len(model_errors) < MIN_BACKTEST_FOLDS:
        raise RuntimeError("Insufficient residuals for uncertainty estimation.")

    q10 = float(np.quantile(model_errors, 0.10))

    q90 = float(np.quantile(model_errors, 0.90))

    future = build_future_months(
        int(selected_monthly.iloc[-1]["year"]),
        int(selected_monthly.iloc[-1]["month"]),
        horizon,
    )

    lower_bounds = []
    upper_bounds = []

    for step, prediction in enumerate(
        forecast_values,
        start=1,
    ):
        scale = np.sqrt(step)

        lower = prediction + q10 * scale
        upper = prediction + q90 * scale

        lower_bounds.append(max(0.0, min(lower, upper)))

        upper_bounds.append(max(0.0, max(lower, upper)))

    future["forecast_real_sales"] = forecast_values
    future["lower_estimate"] = lower_bounds
    future["upper_estimate"] = upper_bounds

    future["selected_model"] = selected_model

    return future


# ============================================================
# OUTPUT: CSV FILES
# ============================================================


def save_monthly_outputs(
    monthly,
    selected_monthly,
    metrics,
    backtest_predictions,
    forecast,
    output_dir,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    monthly.to_csv(
        output_dir / "monthly_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    selected_monthly.to_csv(
        output_dir / "monthly_complete_series.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics.to_csv(
        output_dir / "monthly_backtest_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    backtest_predictions.to_csv(
        output_dir / "monthly_backtest_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    forecast.to_csv(
        output_dir / "monthly_forecast_24_months.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# OUTPUT: FORECAST CHART
# ============================================================


def create_forecast_chart(
    selected_monthly,
    forecast,
    selected_model,
    output_dir,
):
    history_values = selected_monthly["real_sales_monthly"].to_numpy(dtype=float)

    forecast_values = forecast["forecast_real_sales"].to_numpy(dtype=float)

    lower_values = forecast["lower_estimate"].to_numpy(dtype=float)

    upper_values = forecast["upper_estimate"].to_numpy(dtype=float)

    history_positions = np.arange(len(history_values))

    forecast_positions = np.arange(
        len(history_values),
        len(history_values) + len(forecast_values),
    )

    plt.figure(figsize=(16, 7))

    plt.plot(
        history_positions,
        history_values,
        label="Historical real sales",
        linewidth=2,
    )

    plt.plot(
        forecast_positions,
        forecast_values,
        label=f"Forecast - {selected_model}",
        linewidth=2,
        linestyle="--",
    )

    plt.fill_between(
        forecast_positions,
        lower_values,
        upper_values,
        alpha=0.20,
        label="Approximate uncertainty range",
    )

    plt.axvline(
        x=len(history_values) - 0.5,
        linestyle=":",
        linewidth=1.5,
    )

    tick_positions = list(range(0, len(history_values), 6)) + list(
        range(
            len(history_values),
            len(history_values) + len(forecast_values),
            3,
        )
    )

    all_labels = (
        selected_monthly["month_label"].tolist() + forecast["month_label"].tolist()
    )

    tick_labels = [all_labels[position] for position in tick_positions]

    plt.xticks(
        tick_positions,
        tick_labels,
        rotation=45,
        ha="right",
    )

    plt.title(f"Monthly Real Sales Forecast - {selected_model}")

    plt.xlabel("Jalali month")
    plt.ylabel("Real sales (thousand toman, 1400 prices)")

    plt.grid(alpha=0.25)

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "monthly_forecast_24_months.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# OUTPUT: TEXT REPORT
# ============================================================


def create_monthly_report(
    monthly,
    selected_monthly,
    metrics,
    forecast,
    selected_model,
    output_dir,
):
    winner = metrics.loc[metrics["model"] == selected_model].iloc[0]

    first_month = selected_monthly.iloc[0]
    last_month = selected_monthly.iloc[-1]

    lines = [
        "MONTHLY SALES FORECAST REPORT",
        "=" * 55,
        "",
        "TARGET",
        "Real monthly sales in thousand toman, at constant 1400 prices.",
        "",
        "DATA COVERAGE",
        f"Total calendar months: {len(monthly)}",
        f"Complete contiguous months: {len(selected_monthly)}",
        (
            f"Training period: "
            f"{first_month['year']}/{first_month['month']:02d} "
            f"to "
            f"{last_month['year']}/{last_month['month']:02d}"
        ),
        "",
        "MODEL SELECTION",
        f"Selected model: {selected_model}",
        f"Backtest folds: {int(winner['folds'])}",
        f"MAE: {winner['MAE']:.2f}",
        f"RMSE: {winner['RMSE']:.2f}",
        f"sMAPE: {winner['sMAPE_pct']:.2f}%",
        "",
        "MODEL COMPARISON",
    ]

    for row in metrics.itertuples(index=False):
        lines.append(
            f"{row.model}: "
            f"MAE={row.MAE:.2f}, "
            f"RMSE={row.RMSE:.2f}, "
            f"sMAPE={row.sMAPE_pct:.2f}%"
        )

    lines.extend(
        [
            "",
            "FORECAST",
            f"Forecast horizon: {len(forecast)} months",
            ("Forecast total: " f"{forecast['forecast_real_sales'].sum():.2f}"),
            (
                "Average monthly forecast: "
                f"{forecast['forecast_real_sales'].mean():.2f}"
            ),
            "",
            "IMPORTANT LIMITATIONS",
            "- Forecasts are in real prices at the 1400 price level.",
            "- These are not nominal future toman values.",
            "- Uncertainty ranges are approximate, not formal confidence intervals.",
            "- Historical model performance does not guarantee future accuracy.",
            "- Incomplete months were excluded from model training.",
            "- No missing historical month was interpolated.",
        ]
    )

    report_text = "\n".join(lines)

    report_path = output_dir / "monthly_forecast_report.txt"

    report_path.write_text(
        report_text,
        encoding="utf-8",
    )

    return report_text


def create_monthly_analysis_charts(
    selected_monthly,
    output_dir,
):
    """
    Create historical monthly sales analysis charts.
    All sales values are real sales at 1400 purchasing power.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = selected_monthly.copy()
    data = data.sort_values("month_key").reset_index(drop=True)

    data["real_sales_monthly"] = pd.to_numeric(
        data["real_sales_monthly"],
        errors="coerce",
    )

    data = data.dropna(subset=["real_sales_monthly"]).copy()

    if data.empty:
        print("No monthly data available for analysis charts.")
        return

    month_names = {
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

    # Chart 1: Historical monthly real sales
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        data["month_label"].astype(str),
        data["real_sales_monthly"],
        marker="o",
        linewidth=2,
    )

    ax.set_title(
        "Historical Monthly Real Sales",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Real Sales (Thousand Toman, 1400 Prices)")
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=60)

    fig.tight_layout()
    fig.savefig(
        output_dir / "monthly_real_sales_trend.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Chart 2: Month-over-month growth
    data["monthly_change_pct"] = data["real_sales_monthly"].pct_change() * 100

    change_data = data.dropna(subset=["monthly_change_pct"]).copy()

    if not change_data.empty:
        fig, ax = plt.subplots(figsize=(14, 6))

        ax.bar(
            change_data["month_label"].astype(str),
            change_data["monthly_change_pct"],
        )

        ax.axhline(0, linewidth=1, linestyle="--")
        ax.set_title(
            "Month-over-Month Real Sales Change",
            fontsize=15,
            fontweight="bold",
        )
        ax.set_xlabel("Month")
        ax.set_ylabel("Change (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=60)

        fig.tight_layout()
        fig.savefig(
            output_dir / "monthly_sales_growth.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    # Chart 3: Compare the same months across years
    pivot = data.pivot_table(
        index="month",
        columns="year",
        values="real_sales_monthly",
        aggfunc="mean",
    )

    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(13, 6))

        pivot.plot(
            kind="line",
            marker="o",
            linewidth=2,
            ax=ax,
        )

        ax.set_title(
            "Monthly Real Sales Comparison by Year",
            fontsize=15,
            fontweight="bold",
        )
        ax.set_xlabel("Jalali Month")
        ax.set_ylabel("Real Sales (Thousand Toman, 1400 Prices)")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(
            [month_names.get(month, str(month)) for month in range(1, 13)],
            rotation=35,
            ha="right",
        )
        ax.legend(title="Year", loc="best")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(
            output_dir / "monthly_sales_year_comparison.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    print("\nMonthly historical analysis charts saved:")
    print("- monthly_real_sales_trend.png")
    print("- monthly_sales_growth.png")
    print("- monthly_sales_year_comparison.png")


# ============================================================
# MAIN MODULE FUNCTION
# ============================================================


def run_monthly_forecasting(
    df,
    output_dir=OUTPUT_DIR,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("MONTHLY FORECASTING PIPELINE")
    print("=" * 65)

    # 1. Build monthly dataset
    monthly = build_monthly_dataset(df)

    print("\n========== MONTHLY DATA QUALITY ==========")
    print(
        monthly[
            [
                "year",
                "month",
                "expected_days",
                "recorded_days",
                "valid_sales_days",
                "is_complete",
            ]
        ].to_string(index=False)
    )

    # 2. Inspect complete months
    complete_months = monthly.loc[monthly["is_complete"]].copy()

    print("\n========== COMPLETE MONTH INSPECTION ==========")
    print(f"Total calendar months: {len(monthly)}")
    print(f"Complete months: {len(complete_months)}")

    if complete_months.empty:
        raise ValueError("No complete months are available.")

    print("\nLatest complete months:")
    print(
        complete_months[["year", "month", "month_label"]]
        .tail(30)
        .to_string(index=False)
    )

    # 3. Find latest contiguous complete series
    latest_position = monthly.index[monthly["is_complete"]].max()

    positions = [latest_position]
    current = latest_position

    while current > 0:
        previous = current - 1

        previous_row = monthly.iloc[previous]
        current_row = monthly.iloc[current]

        expected_next = _next_month(
            int(previous_row["year"]),
            int(previous_row["month"]),
        )

        actual_current = (
            int(current_row["year"]),
            int(current_row["month"]),
        )

        if not bool(previous_row["is_complete"]):
            break

        if expected_next != actual_current:
            break

        positions.append(previous)
        current = previous

    selected_monthly = monthly.iloc[sorted(positions)].copy().reset_index(drop=True)

    series = selected_monthly["real_sales_monthly"].astype(float).reset_index(drop=True)

    print("\n========== CONTIGUOUS SERIES ==========")
    print(f"Contiguous complete months: {len(series)}")
    print(f"First month: {selected_monthly.iloc[0]['month_label']}")
    print(f"Last month: {selected_monthly.iloc[-1]['month_label']}")

    # 4. Check minimum data
    if len(series) < MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS:
        raise ValueError(
            f"Insufficient contiguous complete months: {len(series)}. "
            f"At least {MIN_TRAIN_MONTHS + MIN_BACKTEST_FOLDS} are required."
        )

    # 5. Backtesting and model selection
    (
        metrics,
        backtest_predictions,
        selected_model,
    ) = run_monthly_backtesting(series)

    # 6. Forecast next 24 months
    forecast = create_monthly_forecast(
        series=series,
        selected_monthly=selected_monthly,
        selected_model=selected_model,
        backtest_predictions=backtest_predictions,
        horizon=FORECAST_HORIZON,
    )

    # 7. Save CSV outputs
    save_monthly_outputs(
        monthly=monthly,
        selected_monthly=selected_monthly,
        metrics=metrics,
        backtest_predictions=backtest_predictions,
        forecast=forecast,
        output_dir=output_dir,
    )

    # 8. Save chart
    create_forecast_chart(
        selected_monthly=selected_monthly,
        forecast=forecast,
        selected_model=selected_model,
        output_dir=output_dir,
    )
    # 8.1 Historical monthly analysis charts
    create_monthly_analysis_charts(
        selected_monthly=selected_monthly,
        output_dir=output_dir,
    )
    # 9. Save report
    report = create_monthly_report(
        monthly=monthly,
        selected_monthly=selected_monthly,
        metrics=metrics,
        forecast=forecast,
        selected_model=selected_model,
        output_dir=output_dir,
    )

    print("\n========== MONTHLY FORECAST ==========")
    print(
        forecast[
            [
                "year",
                "month",
                "forecast_real_sales",
                "lower_estimate",
                "upper_estimate",
            ]
        ].to_string(index=False)
    )

    print("\n========== FINAL RESULT ==========")
    print(f"Selected model: {selected_model}")
    print(f"Backtest MAE: {metrics.iloc[0]['MAE']:.2f}")
    print(f"Backtest RMSE: {metrics.iloc[0]['RMSE']:.2f}")
    print(f"Outputs saved in: {output_dir.resolve()}")
    print("\nMONTHLY FORECASTING COMPLETED")

    return {
        "monthly": monthly,
        "selected_monthly": selected_monthly,
        "metrics": metrics,
        "backtest_predictions": backtest_predictions,
        "forecast": forecast,
        "selected_model": selected_model,
        "report": report,
    }


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("Running monthly forecasting independently...")

    from data_loader import load_sales_data

    from inflation_analysis import (
        load_cpi_data,
        add_real_sales,
    )

    # Load original daily sales.
    daily_sales = load_sales_data()

    # Load CPI data.
    cpi_data = load_cpi_data()

    # Calculate real sales.
    daily_sales = add_real_sales(
        daily_sales,
        cpi_data,
    )

    # Run forecasting.
    run_monthly_forecasting(
        daily_sales,
        OUTPUT_DIR,
    )
