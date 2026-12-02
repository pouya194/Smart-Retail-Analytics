# Smart Retail Analytics

A Python-based retail analytics project for exploring historical sales, adjusting nominal sales for inflation, analyzing calendar effects, forecasting sales, detecting unusual patterns, and generating business-oriented recommendations and dashboards.

> **Public demo notice:** The repository's runnable public demo uses synthetic sales and synthetic CPI data. These datasets are generated for demonstration and testing only. They are not real shop records, official economic statistics, or representative market data. Demo metrics and recommendations must not be interpreted as actual business performance.

## Features

- Sales data loading and validation
- Inflation-adjusted sales analysis using CPI data
- Calendar and event analysis, including holidays
- Daily feature engineering and model evaluation
- Monthly sales forecasting and backtesting
- Anomaly and business-insight analysis
- Business recommendations
- Business scorecard and HTML management dashboard

## Quick start: run the synthetic demo

The public demo does not require the private sales workbook or the official CPI dataset.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Generate synthetic demo data

```powershell
python .\generate_demo_data.py
```

This creates:

- `data/demo/sales_demo.xlsx`
- `data/demo/cpi_demo.parquet`

### 4. Run the demo pipeline

```powershell
python .\run_demo.py
```

The demo runs the analysis pipeline and writes generated reports to:

```text
outputs_demo/
```

If dashboard generation completes successfully, open:

```text
outputs_demo/dashboard.html
```

You can open the HTML file in a web browser.

## Run with your own data

The standard application entry point is:

```powershell
python .\main.py
```

The real-data workflow expects the user to provide the required input files locally:

- `sales_raw.xlsx` in the project root
- `data/economic/cpi_sci.parquet`

The calendar data is read from the project's calendar data directory. Keep the expected calendar files in place.

**Private-data handling:** Real sales data and the CPI file are not included in this public demo. The repository's ignore rules are intended to prevent private sales data, the local CPI dataset, and generated output directories from being committed. Before publishing changes, inspect `git status` and verify that no private or restricted files are staged.

## Output directories

| Directory | Purpose |
|---|---|
| `outputs/` | Outputs from the standard `main.py` workflow |
| `outputs_demo/` | Generated outputs from the synthetic demo |

Generated output directories are excluded from version control. The synthetic input files under `data/demo/` are included so that the demo can be reproduced.

## Data and interpretation notes

- `sales_demo.xlsx` is generated synthetic data. It does not contain actual customer or shop transactions.
- `cpi_demo.parquet` is generated synthetic CPI-like data. It is not published by the Statistical Center of Iran and must not be used as an official inflation measure.
- Forecasting scores, charts, anomaly flags, scorecards, and recommendations produced by the demo are illustrative outputs based on synthetic inputs.
- Model performance on synthetic data does not establish how the models will perform on a real business dataset.
- Real-world analysis depends on data completeness, consistent bookkeeping, appropriate CPI selection, and validation of assumptions.

## Suggested project workflow

1. Run the synthetic demo to verify the installation and understand the pipeline.
2. Review the generated dashboard and reports in `outputs_demo/`.
3. Prepare your own input files locally if you want to run the real-data workflow.
4. Run `python main.py` and review the resulting files in `outputs/`.
5. Validate analytical findings before using them for operational or financial decisions.

## Repository contents

```text
Smart-Retail-Analytics/
├── data/
│   ├── calendar/          # Calendar and event data
│   └── demo/              # Synthetic demo input files
├── outputs/               # Local real-data outputs (not tracked)
├── outputs_demo/          # Local synthetic-demo outputs (not tracked)
├── generate_demo_data.py  # Creates synthetic sales and CPI inputs
├── run_demo.py            # Runs the pipeline using synthetic inputs
├── main.py                # Standard application entry point
├── requirements.txt
├── README.md
└── README.fa.md
```

Other Python modules implement data loading, inflation analysis, forecasting, anomaly analysis, recommendations, scorecards, and dashboard generation.

## Limitations

This project is an analytical and decision-support tool, not an accounting system or audited financial reporting platform. Forecasts and recommendations should be reviewed in context and should not be treated as guarantees.

## License and third-party data

No open-source license is currently specified for this repository. Unless a license is added, do not assume that the source code may be reused, modified, or redistributed.

Calendar datasets and other third-party materials may have their own licenses and attribution requirements. Review the applicable source terms before redistributing them. The local official CPI dataset is intentionally not distributed because its redistribution terms have not been verified.
