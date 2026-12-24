"""Data loading, Pandas/NumPy cleaning, and leak-free feature engineering."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLEAN_DATA_PATH, IBM_TELCO_URL, RAW_DATA_PATH

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Columns kept as ML inputs (excludes customerID, target Churn, and derived cohort label)
RAW_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def download_raw_data(target_path: Path = RAW_DATA_PATH) -> Path:
    """Download the official IBM Telco Customer Churn CSV if not already present."""
    if not target_path.exists():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(IBM_TELCO_URL, target_path)
    return target_path


def assign_tenure_cohort(tenure_months: pd.Series) -> pd.Series:
    """Bucket tenure months into business-friendly lifecycle cohorts."""
    return pd.cut(
        tenure_months,
        bins=[-1, 6, 12, 24, 48, 1000],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)


def clean_telco_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw IBM Telco records using Pandas and NumPy.

    Key data quality steps:
    1. Strip leading/trailing whitespace from all object columns.
    2. Deduplicate on customerID (keep first).
    3. Convert TotalCharges from string (contains 11 blank spaces ' ') to numeric.
       For new customers with tenure == 0, fill TotalCharges with 0.0 (not median,
       because they genuinely have not completed their first billing cycle).
    4. Normalize binary text columns and ensure clean numeric dtypes.
    5. Create tenure_cohort for SQL cohort churn reporting.
    """
    df = df_raw.copy()
    initial_rows = len(df)

    # 1. Strip whitespace
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # 2. Remove duplicates
    df = df.drop_duplicates(subset=["customerID"], keep="first").reset_index(drop=True)
    duplicates_removed = initial_rows - len(df)

    # 3. Clean TotalCharges (famous IBM Telco data quality issue!)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_total_charges = int(df["TotalCharges"].isna().sum())

    # Tenure == 0 customers have no billed total yet -> 0.0 is domain-accurate.
    zero_tenure_mask = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Any remaining unexpected NaN falls back to tenure * MonthlyCharges.
    other_nan_mask = df["TotalCharges"].isna()
    df.loc[other_nan_mask, "TotalCharges"] = (
        df.loc[other_nan_mask, "tenure"] * df.loc[other_nan_mask, "MonthlyCharges"]
    )

    # 4. Enforce clean numeric types
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    # 5. Clean target if present
    if "Churn" in df.columns:
        df["Churn_Flag"] = np.where(df["Churn"].str.lower() == "yes", 1, 0).astype(int)

    # 6. Business cohort column for SQL analytics
    df["tenure_cohort"] = assign_tenure_cohort(df["tenure"])

    summary = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "blank_total_charges_fixed": blank_total_charges,
    }
    return df, summary


def engineer_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Stateless row-level feature engineering (safe inside sklearn FunctionTransformer).

    Because every feature below uses ONLY the row's own values (no global mean,
    median, or target info), it cannot cause train/test data leakage.
    """
    df = df_in[RAW_FEATURE_COLUMNS].copy()

    # Count of active optional services (0 to 6) -> measures product stickiness
    df["addon_count"] = (df[ADDON_COLS] == "Yes").sum(axis=1).astype(float)

    # Average historical monthly spend vs current charge -> detects recent price jump
    safe_tenure = np.where(df["tenure"] > 0, df["tenure"], 1.0)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / safe_tenure,
        df["MonthlyCharges"],
    )
    df["charge_delta_ratio"] = np.where(
        df["avg_monthly_spend"] > 0,
        df["MonthlyCharges"] / df["avg_monthly_spend"],
        1.0,
    )

    # High-risk composite flags rooted in telecom domain knowledge
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    df["is_fiber_no_support"] = (
        (df["InternetService"] == "Fiber optic") & (df["TechSupport"] == "No")
    ).astype(int)
    df["is_new_m2m"] = (
        (df["Contract"] == "Month-to-month") & (df["tenure"] <= 12)
    ).astype(int)
    df["charges_per_addon"] = df["MonthlyCharges"] / (df["addon_count"] + 1.0)

    return df


def load_and_clean(save: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load raw IBM Telco CSV, clean it, and optionally write telco_cleaned.csv."""
    raw_path = download_raw_data()
    df_raw = pd.read_csv(raw_path)
    df_clean, summary = clean_telco_data(df_raw)
    if save:
        CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    return df_clean, summary


if __name__ == "__main__":
    cleaned, stats = load_and_clean(save=True)
    print("Cleaning summary:", stats)
    print("Saved cleaned dataset to:", CLEAN_DATA_PATH)
    print(f"Churn rate: {cleaned['Churn_Flag'].mean() * 100:.2f}%")
