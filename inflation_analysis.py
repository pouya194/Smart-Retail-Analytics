from pathlib import Path
import pandas as pd
import jdatetime

BASE_DIR = Path(__file__).resolve().parent

CPI_FILE = BASE_DIR / "data" / "economic" / "cpi_sci.parquet"


def load_cpi_data(file_path=CPI_FILE):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"CPI file not found: {file_path}")

    cpi = pd.read_parquet(file_path)

    required_columns = ["year", "month", "cpi_index"]

    missing_columns = [
        column for column in required_columns if column not in cpi.columns
    ]

    if missing_columns:
        raise ValueError(f"CPI file is missing required columns: {missing_columns}")

    cpi = cpi[required_columns].copy()

    cpi["year"] = cpi["year"].astype(int)
    cpi["month"] = cpi["month"].astype(int)

    cpi = cpi.rename(columns={"cpi_index": "cpi"})

    return cpi


def add_real_sales(df, cpi_df):
    required_columns = ["year", "month", "sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    adjusted = df.merge(
        cpi_df, on=["year", "month"], how="left", validate="many_to_one"
    )

    if adjusted["cpi"].isna().any():
        missing = adjusted.loc[
            adjusted["cpi"].isna(), ["year", "month"]
        ].drop_duplicates()

        raise ValueError(f"Missing CPI data for these periods:\n{missing}")

    adjusted["real_sales_thousand_toman"] = (
        adjusted["sales_thousand_toman"] * 100 / adjusted["cpi"]
    )

    return adjusted


def analyze_yearly_real_sales(df):
    required_columns = ["year", "sales_thousand_toman", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    yearly_sales = df.groupby("year").agg(
        nominal_sales=("sales_thousand_toman", "sum"),
        real_sales=("real_sales_thousand_toman", "sum"),
        recorded_days=("sales_thousand_toman", "count"),
    )

    yearly_sales["nominal_growth_pct"] = (
        yearly_sales["nominal_sales"].pct_change() * 100
    )

    yearly_sales["real_growth_pct"] = yearly_sales["real_sales"].pct_change() * 100

    return yearly_sales


def analyze_yearly_average_real_sales(df):
    required_columns = ["year", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    yearly_average = df.groupby("year").agg(
        average_real_sales=("real_sales_thousand_toman", "mean"),
        median_real_sales=("real_sales_thousand_toman", "median"),
        recorded_days=("real_sales_thousand_toman", "count"),
    )

    yearly_average["real_growth_pct"] = (
        yearly_average["average_real_sales"].pct_change() * 100
    )

    return yearly_average


def analyze_weekday_real_sales(df):
    required_columns = ["weekday", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    weekday_names = {
        0: "Saturday",
        1: "Sunday",
        2: "Monday",
        3: "Tuesday",
        4: "Wednesday",
        5: "Thursday",
        6: "Friday",
    }

    weekday_sales = df.groupby("weekday").agg(
        average_real_sales=("real_sales_thousand_toman", "mean"),
        median_real_sales=("real_sales_thousand_toman", "median"),
        recorded_days=("real_sales_thousand_toman", "count"),
    )

    weekday_sales["weekday_name"] = weekday_sales.index.map(weekday_names)

    weekday_sales = weekday_sales[
        ["weekday_name", "average_real_sales", "median_real_sales", "recorded_days"]
    ]

    return weekday_sales.sort_values("average_real_sales", ascending=False)


def analyze_weekday_real_sales_by_year(df):
    required_columns = ["year", "weekday", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    weekday_names = {
        0: "Saturday",
        1: "Sunday",
        2: "Monday",
        3: "Tuesday",
        4: "Wednesday",
        5: "Thursday",
        6: "Friday",
    }

    result = (
        df.groupby(["year", "weekday"])
        .agg(
            average_real_sales=("real_sales_thousand_toman", "mean"),
            median_real_sales=("real_sales_thousand_toman", "median"),
            recorded_days=("real_sales_thousand_toman", "count"),
        )
        .reset_index()
    )

    result["weekday_name"] = result["weekday"].map(weekday_names)

    result["yearly_rank"] = result.groupby("year")["average_real_sales"].rank(
        method="min", ascending=False
    )

    return result.sort_values(["year", "yearly_rank"])


def analyze_monthly_real_sales(df):
    required_columns = ["month", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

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

    result = df.groupby("month").agg(
        average_real_sales=("real_sales_thousand_toman", "mean"),
        median_real_sales=("real_sales_thousand_toman", "median"),
        total_real_sales=("real_sales_thousand_toman", "sum"),
        recorded_days=("real_sales_thousand_toman", "count"),
    )

    result["month_name"] = result.index.map(month_names)

    return result.sort_values("average_real_sales", ascending=False)


def analyze_monthly_real_sales_by_year(df):
    required_columns = ["year", "month", "day", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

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

    result = (
        df.groupby(["year", "month"])
        .agg(
            average_real_sales=("real_sales_thousand_toman", "mean"),
            median_real_sales=("real_sales_thousand_toman", "median"),
            recorded_days=("real_sales_thousand_toman", "count"),
        )
        .reset_index()
    )

    result["month_name"] = result["month"].map(month_names)

    result["expected_days"] = result.apply(
        lambda row: (
            jdatetime.j_days_in_month[row["month"] - 1]
            if row["month"] < 12
            else 30 if jdatetime.date(row["year"], 12, 1).isleap() else 29
        ),
        axis=1,
    )

    result["is_complete"] = result["recorded_days"] == result["expected_days"]

    result["yearly_rank"] = (
        result["average_real_sales"]
        .where(result["is_complete"])
        .groupby(result["year"])
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    return result.sort_values(["year", "yearly_rank"])


def analyze_monthly_weekday_real_sales(df):

    required_columns = ["month", "weekday", "real_sales_thousand_toman"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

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

    weekday_names = {
        0: "Saturday",
        1: "Sunday",
        2: "Monday",
        3: "Tuesday",
        4: "Wednesday",
        5: "Thursday",
        6: "Friday",
    }

    result = (
        df.groupby(["month", "weekday"])
        .agg(
            average_real_sales=("real_sales_thousand_toman", "mean"),
            median_real_sales=("real_sales_thousand_toman", "median"),
            recorded_days=("real_sales_thousand_toman", "count"),
        )
        .reset_index()
    )

    result["month_name"] = result["month"].map(month_names)
    result["weekday_name"] = result["weekday"].map(weekday_names)

    return result.sort_values(["month", "weekday"])
