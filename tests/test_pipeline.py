"""Automated verification tests for Customer Churn Intelligence & AI Copilot."""

from __future__ import annotations

import pandas as pd

from src.analytics import (
    get_cohort_churn_analysis,
    get_contract_internet_risk,
    get_customer_360,
    get_executive_kpis,
    get_payment_method_risk,
)
from src.data_loader import RAW_FEATURE_COLUMNS, clean_telco_data, engineer_features, load_and_clean
from src.predictor import predict_and_advise


def test_data_cleaning_fixes_blank_total_charges():
    raw_sample = pd.DataFrame(
        [
            {
                "customerID": " 0001-TEST ",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 50.0,
                "TotalCharges": "   ",
                "Churn": "No",
            }
        ]
    )
    cleaned, summary = clean_telco_data(raw_sample)
    assert summary["blank_total_charges_fixed"] == 1
    assert cleaned.loc[0, "customerID"] == "0001-TEST"
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[0, "tenure_cohort"] == "0-6m"


def test_feature_engineering_is_stateless_and_clean():
    df, _ = load_and_clean(save=False)
    sample = df[RAW_FEATURE_COLUMNS].head(5)
    single = df[RAW_FEATURE_COLUMNS].head(1)
    fe_batch = engineer_features(sample).iloc[0]
    fe_single = engineer_features(single).iloc[0]
    pd.testing.assert_series_equal(fe_batch, fe_single, check_names=False)
    assert "Churn" not in fe_batch.index
    assert "addon_count" in fe_batch.index


def test_sql_analytics_queries_return_valid_results():
    kpis = get_executive_kpis()
    assert kpis["total_customers"] >= 7000
    assert 20.0 <= kpis["churn_rate_pct"] <= 35.0
    cohort_df = get_cohort_churn_analysis()
    assert len(cohort_df) == 5
    seg_df = get_contract_internet_risk()
    assert len(seg_df) >= 6
    pay_df = get_payment_method_risk()
    assert len(pay_df) == 4
    c360 = get_customer_360()
    assert len(c360) >= 7000
    for col in RAW_FEATURE_COLUMNS + ["customerID", "Churn"]:
        assert col in c360.columns, f"Missing expected case-sensitive column: {col}"


def test_end_to_end_prediction_shap_and_rag():
    high_risk_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    }
    res = predict_and_advise(high_risk_customer, customer_id="TEST-HR-01", persist_to_db=False)
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk_tier"] in {"Low", "Medium", "High"}
    assert len(res["shap_drivers"]) == 6
    assert len(res["rag"]["cited_policies"]) >= 1
    assert "POL-" in res["rag"]["recommendation"]
