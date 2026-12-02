from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

CPI_FILE = BASE_DIR / "data" / "economic" / "cpi_sci.parquet"

cpi_df = pd.read_parquet(CPI_FILE)

print("========== CPI DATASET INFO ==========")

print("\nShape:")
print(cpi_df.shape)

print("\nColumns:")
print(cpi_df.columns.tolist())

print("\nData Types:")
print(cpi_df.dtypes)

print("\nFirst 10 Rows:")
print(cpi_df.head(10).to_string(index=False))
print("\n========== CPI COVERAGE CHECK ==========")

target_cpi = cpi_df[
    cpi_df["year"].between(1397, 1403)
].copy()

print("\nYearly Monthly Record Counts:")
print(
    target_cpi.groupby("year")["month"]
    .count()
)

print("\nMissing CPI Values:")
print(target_cpi["cpi_index"].isna().sum())

print("\nDuplicate Year-Month Records:")
print(
    target_cpi.duplicated(
        subset=["year", "month"]
    ).sum()
)

print("\nBase Years:")
print(target_cpi["base_year"].unique())

print("\nFirst and Last Period:")
print(target_cpi["period"].min())
print(target_cpi["period"].max())
print("\n========== BASE YEAR CPI CHECK ==========")

base_year_cpi = cpi_df[
    cpi_df["year"] == 1400
]

print(
    base_year_cpi[
        ["year", "month", "cpi_index"]
    ].to_string(index=False)
)

print("\nAverage CPI in 1400:")
print(base_year_cpi["cpi_index"].mean())