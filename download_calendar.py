
import pandas as pd
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Calendar data directory
DATA_DIR = BASE_DIR / "data" / "calendar"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Years to download
YEARS = range(1397, 1404)

# GitHub calendar repository
BASE_URL = (
    "https://raw.githubusercontent.com/"
    "MiladJoodi/FarsiUI/main/calendar/years"
)

for year in YEARS:

    for file_type in ["holidays", "events"]:

        url = f"{BASE_URL}/{year}/{file_type}.json"

        output_file = DATA_DIR / f"{year}_{file_type}.json"

        try:
            with urlopen(url, timeout=20) as response:
                content = response.read()

            output_file.write_bytes(content)

            print(f"Downloaded: {output_file.name}")

        except (HTTPError, URLError, TimeoutError) as error:
            print(f"Download failed: {year} {file_type}")
            print(error)

print("\nCalendar download process finished.")

import json

# Inspect calendar data structure

sample_file = DATA_DIR / "1397_holidays.json"

with open(sample_file, "r", encoding="utf-8") as file:
    calendar_data = json.load(file)

print("\n========== CALENDAR DATA STRUCTURE ==========")

print("Data type:", type(calendar_data))

if isinstance(calendar_data, dict):
    print("Keys:", calendar_data.keys())

elif isinstance(calendar_data, list):
    print("Number of records:", len(calendar_data))

    if calendar_data:
        print("First record:")
        print(json.dumps(
            calendar_data[0],
            ensure_ascii=False,
            indent=4
        ))

# Inspect calendar event records

items = calendar_data["items"]

print("\n========== CALENDAR ITEMS ==========")

print("Items type:", type(items))
print("Total items:", len(items))

print("\nFirst 3 records:")

for item in items[:3]:
    print(json.dumps(
        item,
        ensure_ascii=False,
        indent=4
    ))
# Inspect non-holiday event records

events_file = DATA_DIR / "1397_events.json"

with open(events_file, "r", encoding="utf-8") as file:
    events_data = json.load(file)

events = events_data["items"]

print("\n========== NON-HOLIDAY EVENTS ==========")

print("Total events:", len(events))

print("\nFirst 5 events:")

for event in events[:5]:
    print(json.dumps(
        event,
        ensure_ascii=False,
        indent=4
    ))
    # Inspect calendar metadata

print("\n========== CALENDAR METADATA ==========")

for key, value in calendar_data.items():

    if key != "items":
        print(f"{key}: {value}")
        # Count calendar records for all years

print("\n========== CALENDAR SUMMARY ==========")

for year in YEARS:

    holidays_file = DATA_DIR / f"{year}_holidays.json"
    events_file = DATA_DIR / f"{year}_events.json"

    with open(holidays_file, "r", encoding="utf-8") as file:
        holidays_data = json.load(file)

    with open(events_file, "r", encoding="utf-8") as file:
        events_data = json.load(file)

    print(
        f"Year {year} | "
        f"Holidays: {len(holidays_data['items'])} | "
        f"Events: {len(events_data['items'])}"
    )
    # Combine all calendar records

all_calendar_records = []

for year in YEARS:

    for file_type in ["holidays", "events"]:

        file_path = DATA_DIR / f"{year}_{file_type}.json"

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        for item in data["items"]:

            title = item.get("title", {})

            all_calendar_records.append({
                "id": item.get("id"),
                "date": item.get("date"),
                "title_fa": title.get("fa"),
                "title_en": title.get("en"),
                "is_holiday": item.get("isHoliday"),
                "categories": ", ".join(item.get("categories", [])),
                "source_type": file_type
            })

calendar_df = pd.DataFrame(all_calendar_records)

calendar_output = DATA_DIR / "calendar_all_years.csv"

calendar_df.to_csv(
    calendar_output,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== CALENDAR EXPORT ==========")
print("Total records:", len(calendar_df))
print("Saved to:", calendar_output)
print(calendar_df.head())
# Calendar data quality check

print("\n========== CALENDAR DATA QUALITY ==========")

print("Total records:", len(calendar_df))

print("Missing dates:", calendar_df["date"].isna().sum())

print("Missing Persian titles:", calendar_df["title_fa"].isna().sum())

print("Duplicate IDs:", calendar_df["id"].duplicated().sum())

print("Duplicate dates:", calendar_df["date"].duplicated().sum())

print("\nRecords by source:")
print(calendar_df["source_type"].value_counts())

print("\nRecords by year:")
print(
    calendar_df["date"]
    .str[:4]
    .value_counts()
    .sort_index()
)
# Inspect dates with multiple calendar events

duplicate_dates = calendar_df[
    calendar_df["date"].duplicated(keep=False)
].sort_values("date")

print("\n========== DUPLICATE CALENDAR DATES ==========")

for date, group in duplicate_dates.groupby("date"):

    print(f"\nDate: {date}")

    for _, row in group.iterrows():
        print(
            f"- {row['title_fa']} "
            f"({row['source_type']})"
        )
        # Standardize calendar dates

calendar_df["date"] = calendar_df["date"].str.replace("-", "/", regex=False)

print("\n========== STANDARDIZED DATES ==========")

print(calendar_df[["date", "title_fa"]].head())
