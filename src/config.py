"""
Configuration constants for the Credit Card Default Risk Prediction project.

Centralizes file paths, random seeds, and feature metadata so every module
and notebook stays consistent and reproducible.
"""

from pathlib import Path

# Reproducibility seed used across splitting, resampling, and modeling
RANDOM_STATE: int = 42

# Project directory paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Official UCI dataset file
RAW_DATASET_PATH: Path = RAW_DATA_DIR / "default of credit card clients.xls"
RAW_SHEET_NAME: str = "Data"

# Column definitions
ID_COL: str = "ID"
RAW_TARGET_COL: str = "default payment next month"
TARGET_COL: str = "default_next_month"

PAY_STATUS_COLS: list[str] = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT_COLS: list[str] = [
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
]
PAY_AMT_COLS: list[str] = [
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
DEMOGRAPHIC_COLS: list[str] = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

# Plain-language dictionary of all 23 predictors + ID + Target
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "ID": "Unique identifier for each credit card client (not predictive; excluded from modeling).",
    "LIMIT_BAL": "Amount of given credit in New Taiwan Dollars (NT$), including individual and family/supplementary credit.",
    "SEX": "Gender (1 = Male, 2 = Female).",
    "EDUCATION": "Education level (1 = Graduate school, 2 = University, 3 = High school, 4 = Others; raw data also contains undocumented codes 0, 5, 6).",
    "MARRIAGE": "Marital status (1 = Married, 2 = Single, 3 = Others; raw data also contains undocumented code 0).",
    "AGE": "Age of the client in years.",
    "PAY_0": "Repayment status in September 2005 (-2 = No consumption, -1 = Paid in full, 0 = Revolving credit used, 1 = 1 month delay, ..., 9 = 9+ months delay).",
    "PAY_2": "Repayment status in August 2005 (same scale as PAY_0).",
    "PAY_3": "Repayment status in July 2005 (same scale as PAY_0).",
    "PAY_4": "Repayment status in June 2005 (same scale as PAY_0).",
    "PAY_5": "Repayment status in May 2005 (same scale as PAY_0).",
    "PAY_6": "Repayment status in April 2005 (same scale as PAY_0).",
    "BILL_AMT1": "Bill statement amount in September 2005 (NT$).",
    "BILL_AMT2": "Bill statement amount in August 2005 (NT$).",
    "BILL_AMT3": "Bill statement amount in July 2005 (NT$).",
    "BILL_AMT4": "Bill statement amount in June 2005 (NT$).",
    "BILL_AMT5": "Bill statement amount in May 2005 (NT$).",
    "BILL_AMT6": "Bill statement amount in April 2005 (NT$).",
    "PAY_AMT1": "Amount of previous payment made in September 2005 (NT$).",
    "PAY_AMT2": "Amount of previous payment made in August 2005 (NT$).",
    "PAY_AMT3": "Amount of previous payment made in July 2005 (NT$).",
    "PAY_AMT4": "Amount of previous payment made in June 2005 (NT$).",
    "PAY_AMT5": "Amount of previous payment made in May 2005 (NT$).",
    "PAY_AMT6": "Amount of previous payment made in April 2005 (NT$).",
    "default payment next month": "Target variable: 1 = Defaulted on next month payment (October 2005), 0 = Did not default.",
}
