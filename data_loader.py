from pathlib import Path
import warnings

import jdatetime
import pandas as pd

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EXCEL_FILE = BASE_DIR / "sales_raw.xlsx"

# The Excel file contains 366 date columns after the year column.
DATE_COLUMNS_COUNT = 366


# ============================================================
# DATA LOADER
# ============================================================


def load_sales_data(file_path=EXCEL_FILE):
    """
    Load daily sales data from the original Excel file.

    Expected Excel structure:
        - First row: date codes
        - First column: Jalali years
        - Remaining date columns: daily sales values

    Returns:
        DataFrame containing:
        year, month, day, jalali_date, weekday,
        sales_thousand_toman, sales_toman
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Sales Excel file not found: {file_path}")

    raw = pd.read_excel(file_path, header=None, engine="openpyxl")

    if raw.empty:
        raise ValueError("The Excel file is empty.")

    required_columns = DATE_COLUMNS_COUNT + 1

    if raw.shape[1] < required_columns:
        raise ValueError(
            f"Unexpected Excel structure. "
            f"Expected at least {required_columns} columns, "
            f"but found {raw.shape[1]}."
        )

    if raw.shape[0] < 2:
        raise ValueError("The Excel file does not contain any sales year rows.")

    records = []
    invalid_sales_count = 0
    negative_sales_count = 0

    # --------------------------------------------------------
    # Read year rows
    # --------------------------------------------------------

    for row_index in range(1, len(raw)):

        year_value = raw.iat[row_index, 0]

        if pd.isna(year_value):
            continue

        try:
            year_number = float(year_value)

            if not year_number.is_integer():
                warnings.warn(
                    f"Non-integer year ignored at Excel row "
                    f"{row_index + 1}: {year_value}"
                )
                continue

            year = int(year_number)

        except (TypeError, ValueError):
            warnings.warn(
                f"Invalid year ignored at Excel row " f"{row_index + 1}: {year_value}"
            )
            continue

        # ----------------------------------------------------
        # Read daily date columns
        # ----------------------------------------------------

        for col_index in range(1, DATE_COLUMNS_COUNT + 1):

            date_code = raw.iat[0, col_index]

            if pd.isna(date_code):
                continue

            try:
                date_number = float(date_code)

                if not date_number.is_integer():
                    continue

                date_code = int(date_number)

                month = date_code // 100
                day = date_code % 100

                # Validate Jalali date
                jalali_day = jdatetime.date(year, month, day)

            except (TypeError, ValueError):
                continue

            # ------------------------------------------------
            # Read sales value
            # ------------------------------------------------

            sales_value = raw.iat[row_index, col_index]

            if pd.isna(sales_value):
                sales_value = pd.NA

            else:
                try:
                    sales_value = float(sales_value)

                    if pd.isna(sales_value):
                        sales_value = pd.NA

                    elif sales_value < 0:
                        negative_sales_count += 1

                except (TypeError, ValueError):
                    invalid_sales_count += 1
                    sales_value = pd.NA

            records.append(
                {
                    "year": year,
                    "month": month,
                    "day": day,
                    "jalali_date": (f"{year:04d}/{month:02d}/{day:02d}"),
                    "weekday": jalali_day.weekday(),
                    "sales_thousand_toman": sales_value,
                }
            )

    # ========================================================
    # BUILD DATAFRAME
    # ========================================================

    if not records:
        raise ValueError("No valid sales records were found in the Excel file.")

    df = pd.DataFrame(records)

    df["sales_thousand_toman"] = pd.to_numeric(
        df["sales_thousand_toman"], errors="coerce"
    )

    df["sales_toman"] = df["sales_thousand_toman"] * 1000

    # ========================================================
    # DATA VALIDATION
    # ========================================================

    duplicate_mask = df.duplicated(subset=["year", "month", "day"], keep=False)

    if duplicate_mask.any():
        duplicate_dates = df.loc[duplicate_mask, "jalali_date"].unique().tolist()

        raise ValueError("Duplicate sales dates found: " f"{duplicate_dates[:10]}")

    df = df.sort_values(["year", "month", "day"]).reset_index(drop=True)

    if invalid_sales_count > 0:
        warnings.warn(
            f"{invalid_sales_count} non-numeric sales values "
            "were converted to missing values."
        )

    if negative_sales_count > 0:
        warnings.warn(
            f"{negative_sales_count} negative sales values "
            "were found. They have been preserved for inspection."
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n========== SALES DATA LOADER SUMMARY ==========")

    print(f"Source file: {file_path}")
    print(f"Data shape: {df.shape}")

    print(f"Year range: " f"{df['year'].min()} - {df['year'].max()}")

    print(
        f"Date range: "
        f"{df['jalali_date'].iloc[0]} - "
        f"{df['jalali_date'].iloc[-1]}"
    )

    print(f"Missing sales values: " f"{df['sales_thousand_toman'].isna().sum()}")

    print(f"Zero sales days: " f"{(df['sales_thousand_toman'] == 0).sum()}")

    print(f"Negative sales values: " f"{negative_sales_count}")

    print(f"Invalid non-numeric sales values: " f"{invalid_sales_count}")

    print(f"Duplicate dates: " f"{df.duplicated(['year', 'month', 'day']).sum()}")

    print("===============================================\n")

    return df
