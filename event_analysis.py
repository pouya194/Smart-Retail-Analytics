import numpy as np
import pandas as pd

# ============================================================
# 1. Shared validation and calculation helpers
# ============================================================


def _validate_columns(df, required_columns, dataframe_name):
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"{dataframe_name} is missing columns: {sorted(missing)}")


def _prepare_sales(df, required_columns=None):
    """
    Validate and prepare sales columns without modifying original data.
    """

    if required_columns is None:
        required_columns = ["sales_thousand_toman"]

    _validate_columns(
        df,
        {"jalali_date", *required_columns},
        "Sales dataframe",
    )

    sales = df[["jalali_date", *required_columns]].copy()

    if sales["jalali_date"].isna().any():
        raise ValueError("Sales dataframe contains missing dates.")

    sales["jalali_date"] = sales["jalali_date"].astype("string").str.strip()

    if sales["jalali_date"].eq("").any():
        raise ValueError("Sales dataframe contains empty dates.")

    if sales["jalali_date"].duplicated().any():
        examples = (
            sales.loc[
                sales["jalali_date"].duplicated(keep=False),
                "jalali_date",
            ]
            .drop_duplicates()
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Sales dataframe contains duplicate dates. " f"Examples: {examples}"
        )

    for column in required_columns:
        sales[column] = pd.to_numeric(
            sales[column],
            errors="coerce",
        )

        if (sales[column].dropna() < 0).any():
            raise ValueError(f"Sales column '{column}' contains negative values.")

    return sales


def _prepare_flags(df, flag_columns):
    """
    Validate boolean flags and reject unknown or missing values.
    """

    result = df.copy()

    true_values = {"true", "1", "yes"}
    false_values = {"false", "0", "no"}

    def parse_flag(value):
        if pd.isna(value):
            return pd.NA

        if isinstance(value, (bool, np.bool_)):
            return bool(value)

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            if value == 1:
                return True
            if value == 0:
                return False
            return pd.NA

        text = str(value).strip().lower()

        if text in true_values:
            return True

        if text in false_values:
            return False

        return pd.NA

    for column in flag_columns:
        _validate_columns(
            result,
            {column},
            "Sales dataframe",
        )

        parsed = result[column].map(parse_flag)

        if parsed.isna().any():
            examples = (
                result.loc[parsed.isna(), column].drop_duplicates().head(10).tolist()
            )

            raise ValueError(
                f"Column '{column}' contains missing or invalid "
                f"boolean values. Examples: {examples}"
            )

        result[column] = parsed.astype(bool)

    return result


def _percentage_difference(numerator, denominator):
    """
    Calculate percentage difference safely.
    Returns NaN when denominator is missing or zero.
    """

    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    result = pd.Series(
        np.nan,
        index=numerator.index,
        dtype="float64",
    )

    valid = denominator.notna() & denominator.ne(0) & numerator.notna()

    result.loc[valid] = (numerator.loc[valid] / denominator.loc[valid] - 1) * 100

    return result


def _aggregate_comparison(df, group_columns, prefix=""):
    """
    Calculate nominal and real sales statistics.
    """

    aggregations = {
        "average_sales": (
            "sales_thousand_toman",
            "mean",
        ),
        "median_sales": (
            "sales_thousand_toman",
            "median",
        ),
        "recorded_days": (
            "sales_thousand_toman",
            "count",
        ),
        "total_sales": (
            "sales_thousand_toman",
            lambda values: values.sum(min_count=1),
        ),
    }

    if "real_sales_thousand_toman" in df.columns:
        aggregations.update(
            {
                "real_average_sales": (
                    "real_sales_thousand_toman",
                    "mean",
                ),
                "real_median_sales": (
                    "real_sales_thousand_toman",
                    "median",
                ),
                "real_recorded_days": (
                    "real_sales_thousand_toman",
                    "count",
                ),
                "real_total_sales": (
                    "real_sales_thousand_toman",
                    lambda values: values.sum(min_count=1),
                ),
            }
        )

    result = df.groupby(group_columns, observed=True).agg(**aggregations).reset_index()

    return result


def _build_yearly_comparison(
    comparison,
    flag_column,
    prefix="",
    metric_source_prefix="",
):
    """
    Convert grouped comparison results into one row per year.

    metric_source_prefix selects nominal or real sales columns.
    """

    result = pd.DataFrame(index=sorted(comparison["year"].unique()))

    result.index.name = "year"

    metrics = [
        "average_sales",
        "median_sales",
        "recorded_days",
        "total_sales",
    ]

    for metric in metrics:
        source_column = f"{metric_source_prefix}{metric}"

        for flag_value, suffix in [
            (True, "event"),
            (False, "regular"),
        ]:

            subset = comparison[comparison[flag_column] == flag_value].set_index("year")

            column_name = f"{prefix}{suffix}_{metric}"

            if source_column in subset.columns:
                result[column_name] = subset[source_column].reindex(result.index)
            else:
                result[column_name] = np.nan

    result[f"{prefix}difference_percentage"] = _percentage_difference(
        result[f"{prefix}event_average_sales"],
        result[f"{prefix}regular_average_sales"],
    )

    return result


# ============================================================
# 2. Event title analysis
# ============================================================


def analyze_events(df, calendar_df):
    """
    Calculate sales statistics for each calendar event title.

    Multiple events on the same date are intentionally retained.
    Each event title receives the sales value of its matching date.

    Both nominal and real sales are analyzed when available.
    """

    _validate_columns(
        calendar_df,
        {"date", "title_fa"},
        "Calendar dataframe",
    )

    sales_columns = ["sales_thousand_toman"]

    if "real_sales_thousand_toman" in df.columns:
        sales_columns.append("real_sales_thousand_toman")

    sales = _prepare_sales(df, sales_columns)

    events = calendar_df[["date", "title_fa"]].copy()

    if events["date"].isna().any():
        raise ValueError("Calendar contains missing event dates.")

    events["date"] = events["date"].astype("string").str.strip()

    if events["date"].eq("").any():
        raise ValueError("Calendar contains empty event dates.")

    event_sales = events.merge(
        sales,
        left_on="date",
        right_on="jalali_date",
        how="left",
        validate="many_to_one",
    )

    aggregations = {
        "occurrence_count": ("date", "size"),
        "recorded_days": (
            "sales_thousand_toman",
            "count",
        ),
        "average_sales": (
            "sales_thousand_toman",
            "mean",
        ),
        "median_sales": (
            "sales_thousand_toman",
            "median",
        ),
        "total_sales": (
            "sales_thousand_toman",
            lambda values: values.sum(min_count=1),
        ),
    }

    if "real_sales_thousand_toman" in sales.columns:
        aggregations.update(
            {
                "real_recorded_days": (
                    "real_sales_thousand_toman",
                    "count",
                ),
                "real_average_sales": (
                    "real_sales_thousand_toman",
                    "mean",
                ),
                "real_median_sales": (
                    "real_sales_thousand_toman",
                    "median",
                ),
                "real_total_sales": (
                    "real_sales_thousand_toman",
                    lambda values: values.sum(min_count=1),
                ),
            }
        )

    result = (
        event_sales.groupby(
            "title_fa",
            dropna=False,
            observed=True,
        )
        .agg(**aggregations)
        .reset_index()
    )

    result = result.sort_values(
        ["average_sales", "recorded_days"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)

    return result


# ============================================================
# 3. Event days vs regular days
# ============================================================


def compare_event_vs_regular_days(df):
    """
    Compare event days with regular days, separately for each year.
    Includes nominal and real sales when available.
    """

    _validate_columns(
        df,
        {
            "year",
            "has_event",
            "sales_thousand_toman",
        },
        "Sales dataframe",
    )

    sales_columns = ["sales_thousand_toman"]

    if "real_sales_thousand_toman" in df.columns:
        sales_columns.append("real_sales_thousand_toman")

    sales = _prepare_sales(df, sales_columns)

    sales["year"] = df.loc[sales.index, "year"]
    sales["has_event"] = df.loc[sales.index, "has_event"]

    sales = _prepare_flags(
        sales,
        ["has_event"],
    )

    sales = sales.dropna(subset=["sales_thousand_toman"]).copy()

    comparison = _aggregate_comparison(
        sales,
        ["year", "has_event"],
    )

    result = _build_yearly_comparison(
        comparison,
        "has_event",
    )

    if "real_average_sales" in comparison.columns:
        real_result = _build_yearly_comparison(
            comparison,
            "has_event",
            "real_",
            "real_",
        )

        result = result.join(real_result)

    return result.round(2)


# ============================================================
# 4. Official holidays vs regular days
# ============================================================


def compare_holiday_vs_regular_days(df):
    """
    Compare official holidays with non-holidays, separately by year.
    Includes nominal and real sales when available.
    """

    _validate_columns(
        df,
        {
            "year",
            "has_holiday",
            "sales_thousand_toman",
        },
        "Sales dataframe",
    )

    sales_columns = ["sales_thousand_toman"]

    if "real_sales_thousand_toman" in df.columns:
        sales_columns.append("real_sales_thousand_toman")

    sales = _prepare_sales(df, sales_columns)

    sales["year"] = df.loc[sales.index, "year"]
    sales["has_holiday"] = df.loc[sales.index, "has_holiday"]

    sales = _prepare_flags(
        sales,
        ["has_holiday"],
    )

    sales = sales.dropna(subset=["sales_thousand_toman"]).copy()

    comparison = _aggregate_comparison(
        sales,
        ["year", "has_holiday"],
    )

    result = _build_yearly_comparison(
        comparison,
        "has_holiday",
    )

    if "real_average_sales" in comparison.columns:
        real_result = _build_yearly_comparison(
            comparison,
            "has_holiday",
            "real_",
            "real_",
        )

        result = result.join(real_result)

    return result.round(2)


# ============================================================
# 5. Four calendar day categories
# ============================================================


def compare_day_categories(df):
    """
    Compare sales across four calendar day categories.

    Categories:
    - Regular Day
    - Non-Holiday Event
    - Holiday Only
    - Holiday + Event
    """

    _validate_columns(
        df,
        {
            "has_holiday",
            "has_nonholiday_event",
            "sales_thousand_toman",
        },
        "Sales dataframe",
    )

    sales_columns = ["sales_thousand_toman"]

    if "real_sales_thousand_toman" in df.columns:
        sales_columns.append("real_sales_thousand_toman")

    sales = _prepare_sales(df, sales_columns)

    sales["has_holiday"] = df.loc[
        sales.index,
        "has_holiday",
    ]

    sales["has_nonholiday_event"] = df.loc[
        sales.index,
        "has_nonholiday_event",
    ]

    sales = _prepare_flags(
        sales,
        [
            "has_holiday",
            "has_nonholiday_event",
        ],
    )

    sales = sales.dropna(subset=["sales_thousand_toman"]).copy()

    conditions = [
        (~sales["has_holiday"] & ~sales["has_nonholiday_event"]),
        (~sales["has_holiday"] & sales["has_nonholiday_event"]),
        (sales["has_holiday"] & ~sales["has_nonholiday_event"]),
        (sales["has_holiday"] & sales["has_nonholiday_event"]),
    ]

    categories = [
        "Regular Day",
        "Non-Holiday Event",
        "Holiday Only",
        "Holiday + Event",
    ]

    sales["day_category"] = pd.Categorical(
        np.select(
            conditions,
            categories,
            default="Regular Day",
        ),
        categories=categories,
        ordered=True,
    )

    aggregations = {
        "average_sales": (
            "sales_thousand_toman",
            "mean",
        ),
        "median_sales": (
            "sales_thousand_toman",
            "median",
        ),
        "total_sales": (
            "sales_thousand_toman",
            lambda values: values.sum(min_count=1),
        ),
        "recorded_days": (
            "sales_thousand_toman",
            "count",
        ),
    }

    if "real_sales_thousand_toman" in sales.columns:
        aggregations.update(
            {
                "real_average_sales": (
                    "real_sales_thousand_toman",
                    "mean",
                ),
                "real_median_sales": (
                    "real_sales_thousand_toman",
                    "median",
                ),
                "real_total_sales": (
                    "real_sales_thousand_toman",
                    lambda values: values.sum(min_count=1),
                ),
                "real_recorded_days": (
                    "real_sales_thousand_toman",
                    "count",
                ),
            }
        )

    result = (
        sales.groupby(
            "day_category",
            observed=False,
        )
        .agg(**aggregations)
        .reset_index()
    )

    return result.round(2)


# ============================================================
# 6. Non-holiday events vs regular days
# ============================================================


def compare_nonholiday_events(df):
    """
    Compare non-holiday event days with regular non-holiday days,
    separately for each year.

    Includes nominal and real sales when available.
    """

    _validate_columns(
        df,
        {
            "year",
            "has_holiday",
            "has_nonholiday_event",
            "sales_thousand_toman",
        },
        "Sales dataframe",
    )

    sales_columns = ["sales_thousand_toman"]

    if "real_sales_thousand_toman" in df.columns:
        sales_columns.append("real_sales_thousand_toman")

    sales = _prepare_sales(df, sales_columns)

    sales["year"] = df.loc[
        sales.index,
        "year",
    ]

    sales["has_holiday"] = df.loc[
        sales.index,
        "has_holiday",
    ]

    sales["has_nonholiday_event"] = df.loc[
        sales.index,
        "has_nonholiday_event",
    ]

    sales = _prepare_flags(
        sales,
        [
            "has_holiday",
            "has_nonholiday_event",
        ],
    )

    sales = sales[~sales["has_holiday"]].dropna(subset=["sales_thousand_toman"]).copy()

    comparison = _aggregate_comparison(
        sales,
        ["year", "has_nonholiday_event"],
    )

    result = _build_yearly_comparison(
        comparison,
        "has_nonholiday_event",
    )

    if "real_average_sales" in comparison.columns:
        real_result = _build_yearly_comparison(
            comparison,
            "has_nonholiday_event",
            "real_",
            "real_",
        )

        result = result.join(real_result)

    return result.round(2)
