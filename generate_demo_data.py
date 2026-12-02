from pathlib import Path

import jdatetime
import numpy as np
import pandas as pd

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / "data" / "demo"

SALES_FILE = DEMO_DIR / "sales_demo.xlsx"
CPI_FILE = DEMO_DIR / "cpi_demo.parquet"

YEARS = range(1397, 1404)
RANDOM_SEED = 1942

# Synthetic monthly CPI levels.
# These are illustrative values, NOT official Iranian CPI data.
ANNUAL_CPI_LEVELS = {
    1397: 25,
    1398: 32,
    1399: 52,
    1400: 100,
    1401: 145,
    1402: 220,
    1403: 315,
}

MONTH_FACTORS = np.array(
    [
        0.90,
        0.91,
        0.95,
        0.98,
        1.00,
        1.08,
        1.10,
        1.04,
        0.99,
        1.02,
        1.05,
        1.12,
    ]
)


# ============================================================
# JALALI DATE CODES
# ============================================================


def build_date_codes():
    codes = []

    # Farvardin to Shahrivar: 31 days each
    for month in range(1, 7):
        for day in range(1, 32):
            codes.append(month * 100 + day)

    # Mehr to Bahman: 30 days each
    for month in range(7, 12):
        for day in range(1, 31):
            codes.append(month * 100 + day)

    # Esfand: 30 days (12/30 is invalid in non-leap years)
    for day in range(1, 31):
        codes.append(1200 + day)

    return codes


# ============================================================
# SYNTHETIC SALES DATA
# ============================================================


def generate_sales_data():
    rng = np.random.default_rng(RANDOM_SEED)

    date_codes = build_date_codes()

    raw = pd.DataFrame(
        index=range(len(YEARS) + 1),
        columns=range(367),
    )

    raw.iat[0, 0] = None

    for col, code in enumerate(date_codes, start=1):
        raw.iat[0, col] = code

    for row, year in enumerate(YEARS, start=1):
        raw.iat[row, 0] = year

        annual_growth = 1 + (year - 1397) * 0.10

        for col, code in enumerate(date_codes, start=1):
            month = code // 100
            day = code % 100

            try:
                current_date = jdatetime.date(year, month, day)
            except ValueError:
                continue

            weekday_factor = (
                1.10
                if current_date.weekday() in (3, 4)
                else 0.96 if current_date.weekday() == 5 else 1.0
            )

            seasonal_factor = MONTH_FACTORS[month - 1]

            daily_noise = rng.normal(1.0, 0.18)
            daily_noise = max(daily_noise, 0.45)

            # Illustrative sales in thousand toman.
            sales = (
                6500 * annual_growth * seasonal_factor * weekday_factor * daily_noise
            )

            raw.iat[row, col] = round(max(sales, 500), 2)

    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    raw.to_excel(
        SALES_FILE,
        index=False,
        header=False,
        engine="openpyxl",
    )

    print(f"Synthetic sales workbook created: {SALES_FILE}")
    print(f"Years: {min(YEARS)}-{max(YEARS)}")
    print(f"Date columns: {len(date_codes)}")


# ============================================================
# SYNTHETIC CPI DATA
# ============================================================


def generate_cpi_data():
    records = []

    for year in YEARS:
        annual_level = ANNUAL_CPI_LEVELS[year]

        for month in range(1, 13):
            monthly_factor = MONTH_FACTORS[month - 1]

            # Small deterministic within-year variation.
            progress = (month - 1) / 11
            level = annual_level * (0.96 + 0.08 * progress)

            records.append(
                {
                    "year": year,
                    "month": month,
                    "cpi_index": round(level * monthly_factor, 4),
                    "data_type": "synthetic",
                }
            )

    cpi = pd.DataFrame(records)

    # Normalize 1400 annual average to 100.
    base_average = cpi.loc[
        cpi["year"] == 1400,
        "cpi_index",
    ].mean()

    cpi["cpi_index"] = (cpi["cpi_index"] / base_average * 100).round(4)

    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    cpi.to_parquet(
        CPI_FILE,
        index=False,
    )

    print(f"Synthetic CPI file created: {CPI_FILE}")
    print(f"Rows: {len(cpi)}")
    print("Base year: 1400 = 100 (annual average)")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    generate_sales_data()
    generate_cpi_data()

    print("\nSynthetic Demo data generation completed.")
