"""ETL script: loads cleaned IBM Telco records into normalized 3NF tables."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from src.config import CLEAN_DATA_PATH
from src.data_loader import load_and_clean
from src.db import get_engine, init_schema


def _to_bool(series: pd.Series, is_postgres: bool) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map({"yes": True, "no": False})
    if is_postgres:
        return mapped.astype(bool)
    return mapped.astype(int)


def run_etl(reload_data: bool = True) -> dict[str, int | str]:
    """Run clean -> normalize -> load pipeline into PostgreSQL or SQLite."""
    if CLEAN_DATA_PATH.exists():
        df = pd.read_csv(CLEAN_DATA_PATH)
    else:
        df, _ = load_and_clean(save=True)

    engine = get_engine()
    dialect = init_schema(engine)
    is_pg = dialect == "postgresql"

    customers_df = pd.DataFrame(
        {
            "customer_id": df["customerID"],
            "gender": df["gender"],
            "senior_citizen": df["SeniorCitizen"].astype(int),
            "partner": _to_bool(df["Partner"], is_pg),
            "dependents": _to_bool(df["Dependents"], is_pg),
        }
    )

    services_df = pd.DataFrame(
        {
            "customer_id": df["customerID"],
            "phone_service": _to_bool(df["PhoneService"], is_pg),
            "multiple_lines": df["MultipleLines"],
            "internet_service": df["InternetService"],
            "online_security": df["OnlineSecurity"],
            "online_backup": df["OnlineBackup"],
            "device_protection": df["DeviceProtection"],
            "tech_support": df["TechSupport"],
            "streaming_tv": df["StreamingTV"],
            "streaming_movies": df["StreamingMovies"],
        }
    )

    billing_df = pd.DataFrame(
        {
            "customer_id": df["customerID"],
            "tenure_months": df["tenure"].astype(int),
            "tenure_cohort": df["tenure_cohort"],
            "contract_type": df["Contract"],
            "paperless_billing": _to_bool(df["PaperlessBilling"], is_pg),
            "payment_method": df["PaymentMethod"],
            "monthly_charges": df["MonthlyCharges"].astype(float),
            "total_charges": df["TotalCharges"].astype(float),
        }
    )

    labels_df = pd.DataFrame(
        {
            "customer_id": df["customerID"],
            "churn": df["Churn_Flag"].astype(bool if is_pg else int),
            "dataset_tag": "IBM_Telco_v1",
        }
    )

    with engine.begin() as conn:
        if reload_data:
            # Delete child tables before parent to respect foreign key constraints
            for table in ("churn_labels", "customer_billing", "customer_services", "customers"):
                conn.execute(text(f"DELETE FROM {table}"))

        customers_df.to_sql("customers", conn, if_exists="append", index=False, chunksize=500)
        services_df.to_sql("customer_services", conn, if_exists="append", index=False, chunksize=500)
        billing_df.to_sql("customer_billing", conn, if_exists="append", index=False, chunksize=500)
        labels_df.to_sql("churn_labels", conn, if_exists="append", index=False, chunksize=500)

    return {
        "dialect": dialect,
        "customers": len(customers_df),
        "customer_services": len(services_df),
        "customer_billing": len(billing_df),
        "churn_labels": len(labels_df),
    }


if __name__ == "__main__":
    summary = run_etl(reload_data=True)
    print("ETL completed:", summary)
