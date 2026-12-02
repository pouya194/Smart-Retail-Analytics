from pathlib import Path

from main import main

# ============================================================
# DEMO CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DEMO_SALES_FILE = BASE_DIR / "data" / "demo" / "sales_demo.xlsx"

DEMO_CPI_FILE = BASE_DIR / "data" / "demo" / "cpi_demo.parquet"

DEMO_OUTPUT_DIR = BASE_DIR / "outputs_demo"


# ============================================================
# VALIDATION
# ============================================================


def validate_demo_files():

    required_files = [
        DEMO_SALES_FILE,
        DEMO_CPI_FILE,
    ]

    missing_files = [
        file_path for file_path in required_files if not file_path.exists()
    ]

    if missing_files:
        missing_text = "\n".join(str(path) for path in missing_files)

        raise FileNotFoundError(
            "Demo input files are missing:\n"
            f"{missing_text}\n\n"
            "Run generate_demo_data.py first."
        )


# ============================================================
# RUN DEMO
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SMART RETAIL ANALYTICS - PUBLIC DEMO")
    print("SYNTHETIC DATA ONLY")
    print("=" * 70)

    validate_demo_files()

    main(
        sales_file=DEMO_SALES_FILE,
        cpi_file=DEMO_CPI_FILE,
        output_dir=DEMO_OUTPUT_DIR,
    )

    print("\nPublic Demo completed.")
    print(f"Demo outputs: {DEMO_OUTPUT_DIR}")
