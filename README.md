# Smart Retail Analytics

**A data analytics and forecasting project for daily retail sales in Iran (Jalali calendar, 1397–1403).**

[فارسی](README.fa.md)

## Overview

Smart Retail Analytics analyzes historical daily retail sales, adjusts nominal revenue for inflation, studies calendar and event effects, detects unusual sales behavior, evaluates sales volatility and risk, and generates forecasting outputs and a management dashboard.

The project is designed to turn historical sales records into practical management insights. It does **not** include customer-level or product-level analytics because those datasets are not part of the current input data.

## Key capabilities

- **Sales data preparation:** validation and preparation of daily sales records using Jalali dates.
- **Inflation adjustment:** conversion of nominal sales into real sales using the Consumer Price Index (CPI), with 1400 as the base year.
- **Calendar and event analysis:** comparison of sales on holidays, non-holiday event dates, and regular dates.
- **Daily forecasting:** machine-learning-based daily sales forecasting, including recursive 7-day and 30-day projections.
- **Monthly forecasting:** monthly forecasting with backtesting across historical test folds.
- **Anomaly detection:** identification of unusually high or low sales days, severity summaries, and anomaly rates by year and month.
- **Volatility and risk analysis:** monthly sales volatility, drawdown analysis, and heuristic risk classifications.
- **Business recommendations:** generation of data-driven operational recommendations.
- **Business scorecard:** a monthly management scorecard.
- **Management dashboard:** a generated HTML dashboard that brings key outputs together.

## Data

### Sales data (private input)

The original sales workbook is named `sales_raw.xlsx`. It is intentionally excluded from this public repository because it contains private business data.

To run the project, place your own compatible `sales_raw.xlsx` file in the project root. The workbook must contain daily sales records with the fields expected by `data_loader.py`, including the Jalali year, month, day, and sales amount. Review `data_loader.py` for the exact column names and validation rules before preparing a replacement workbook.

The analyzed historical dataset contained:

- **2,557** daily date rows
- Jalali date range: **1397/01/01–1403/12/30**
- **136** missing/invalid sales observations
- **99** zero-sales days
- **2,421** valid real-sales observations used in analyses that require valid sales

Missing and zero-sales observations are not interchangeable. The project excludes invalid observations from analyses where a valid sales value is required.

### Calendar and event data

Calendar JSON files and the combined calendar CSV cover Jalali years 1397–1403. The downloader references the [MiladJoodi/FarsiUI](https://github.com/MiladJoodi/FarsiUI) repository.

The calendar dataset contained 545 event records across 538 unique dates. Calendar matching and event definitions should be considered when interpreting comparisons.

### Inflation data

Consumer Price Index (CPI) data was obtained from the official website of the **Statistical Center of Iran (SCI)**. The dataset is stored in Parquet format at:

`data/economic/cpi_sci.parquet`

It covers 1397–1403, with **1400 as the base year** for inflation-adjusted sales calculations. The exact original publication page and redistribution terms have not yet been documented; verify the source and applicable terms before redistributing the CPI file.

## Technology stack

- Python
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- statsmodels
- SciPy
- jdatetime
- PyArrow
- openpyxl

Pinned package versions are listed in `requirements.txt`.

## Project structure

```text
Smart-Retail-Analytics/
├── data/
│   ├── calendar/
│   │   ├── 1397_events.json
│   │   ├── 1397_holidays.json
│   │   ├── ...
│   │   └── calendar_all_years.csv
│   └── economic/
│       └── cpi_sci.parquet
├── outputs/                       # Generated locally; not committed
├── anomaly_insights.py
├── business_recommendations.py
├── business_scorecard.py
├── daily_sales_distribution.py
├── data_loader.py
├── download_calendar.py
├── event_analysis.py
├── extreme_sales_days.py
├── extreme_sales_patterns.py
├── holiday_event_regular_analysis.py
├── inflation_analysis.py
├── main.py
├── monthly_forecasting.py
├── sales_anomaly_detection.py
├── sales_volatility_risk.py
├── top_sales_events.py
├── yearly_holiday_vs_regular.py
├── requirements.txt
├── README.md
└── README.fa.md
```

Some utility scripts and local data files may be present in a working copy but are not required to be published with private business data.

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Smart-Retail-Analytics
```

Replace `<YOUR_REPOSITORY_URL>` with the URL of your GitHub repository.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the required input data

- Place your compatible `sales_raw.xlsx` file in the repository root.
- Ensure the calendar files exist under `data/calendar/`.
- Ensure `data/economic/cpi_sci.parquet` exists.

The private sales workbook is not distributed with this repository. Do not commit it.

### 5. Run the full analysis

```bash
python main.py
```

The pipeline prepares the data, runs the analysis and forecasting modules, creates business recommendations and the scorecard, and generates the management dashboard.

## Latest recorded results

The following figures describe the latest successful run on the project's current dataset. They are historical run results, not guarantees that another dataset will produce the same results.

| Area | Recorded result |
|---|---:|
| Daily sales rows | 2,557 |
| Valid real-sales observations | 2,421 |
| Detected anomalies | 165 |
| Overall anomaly rate | 6.82% |
| Monthly volatility records | 77 |
| Average 3-month volatility | 38.60% |
| Maximum observed monthly drawdown | -76.47% |
| Monthly forecast backtesting folds | 8 |
| Monthly forecast model selected | ETS |
| Monthly forecast MAE | 36,163.38 |
| Monthly forecast RMSE | 44,936.85 |
| Monthly forecast sMAPE | 15.64% |
| Daily forecast model selected | Gradient Boosting (learning rate 0.02, depth 2) |
| Daily forecast test MAE | 4,230.30 |
| Daily forecast test RMSE | 5,707.30 |
| Daily forecast test R² | 0.275 |
| Daily forecast test WAPE | 48.67% |
| Latest scorecard month | 1403/10 |
| Latest scorecard | 50/100 — Needs Attention |

Sales amounts and error metrics are expressed in the units used by the project (`thousand toman`) unless otherwise specified.

### Interpretation notes

- The daily forecasting model's test performance is modest. Forecasts should be treated as decision-support estimates, not precise predictions.
- The monthly and daily forecast metrics come from different validation procedures and should not be compared as if they were measured on an identical test setup.
- Volatility risk categories are management heuristics, not statistical probabilities or guarantees of future loss.
- Holiday/event comparisons show associations in the observed data; they do not establish that an event caused a sales change.
- Missing and zero-sales days can affect averages, rankings, volatility, and model performance. Check data quality before making business decisions.

## Generated outputs

The pipeline writes generated charts, CSV summaries, reports, and the HTML dashboard to `outputs/`.

After a successful run, open:

```text
outputs/dashboard.html
```

The `outputs/` directory is generated locally and is excluded from version control by `.gitignore`.

## Reproducibility and limitations

- Results depend on the input sales workbook, calendar records, CPI data, and the versions listed in `requirements.txt`.
- The current project analyzes aggregate daily sales. It cannot explain customer behavior, product performance, inventory turnover, or customer retention without corresponding transaction-, product-, inventory-, or customer-level data.
- The CPI source is attributed to SCI, but the exact source-page URL and redistribution terms still need to be recorded.
- The project is an analytical portfolio project and should not be interpreted as audited financial reporting.

## Data privacy

Do not publish private sales workbooks, customer information, credentials, or confidential business records. The repository's `.gitignore` excludes `sales_raw.xlsx`, `.venv/`, and generated `outputs/`, but always inspect `git status` before committing.

## License

No license has been assigned yet. Unless a license is added, all rights to the original project code remain with its author. Third-party datasets and calendar resources remain subject to their respective terms.
