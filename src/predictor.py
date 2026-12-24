"""End-to-end single-customer prediction, SHAP explanation, RAG guidance & DB logging."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd

from src.config import MODEL_METADATA_PATH, MODEL_PIPELINE_PATH
from src.data_loader import RAW_FEATURE_COLUMNS
from src.db import log_prediction
from src.explain import explain_customer
from src.rag_copilot import generate_retention_guidance

_PIPELINE = None
_METADATA: dict[str, Any] | None = None


def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Load and cache trained sklearn pipeline + metadata."""
    global _PIPELINE, _METADATA
    if _PIPELINE is None:
        if not MODEL_PIPELINE_PATH.exists() or not MODEL_METADATA_PATH.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python -m src.train_ml` first."
            )
        _PIPELINE = joblib.load(MODEL_PIPELINE_PATH)
        _METADATA = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return _PIPELINE, _METADATA


def classify_risk_tier(probability: float, metadata: dict[str, Any]) -> str:
    """Map churn probability to Low / Medium / High tier."""
    tiers = metadata.get("risk_tiers", {"low_below": 0.25, "high_at_or_above": 0.55})
    if probability >= tiers["high_at_or_above"]:
        return "High"
    if probability >= tiers["low_below"]:
        return "Medium"
    return "Low"


def predict_and_advise(
    customer: dict[str, Any],
    *,
    customer_id: str | None = None,
    user_question: str = "",
    threshold_override: float | None = None,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Run ML inference + SHAP + policy-grounded RAG + audit logging."""
    pipeline, metadata = load_model_bundle()

    row = {col: customer[col] for col in RAW_FEATURE_COLUMNS}
    df_row = pd.DataFrame([row])

    prob = float(pipeline.predict_proba(df_row)[0, 1])
    threshold = float(threshold_override if threshold_override is not None else metadata["tuned_threshold"])
    predicted_churn = bool(prob >= threshold)
    risk_tier = classify_risk_tier(prob, metadata)
    monthly_risk = round(prob * float(customer["MonthlyCharges"]), 2)

    shap_drivers = explain_customer(pipeline, df_row, top_k=6)
    rag_out = generate_retention_guidance(
        customer=row,
        churn_probability=prob,
        risk_tier=risk_tier,
        shap_drivers=shap_drivers,
        user_question=user_question,
    )

    if persist_to_db:
        log_prediction(
            customer_id=customer_id,
            model_name=str(metadata["best_model"]),
            churn_probability=prob,
            threshold_used=threshold,
            predicted_churn=predicted_churn,
            risk_tier=risk_tier,
            monthly_revenue_risk=monthly_risk,
            top_shap_drivers=shap_drivers,
            rag_mode=str(rag_out["mode"]),
            cited_policies=list(rag_out["cited_policies"]),
            recommendation_text=str(rag_out["recommendation"]),
            input_snapshot=row,
        )

    return {
        "customer_id": customer_id or "CUSTOM-INPUT",
        "model_name": str(metadata["best_model"]),
        "churn_probability": round(prob, 4),
        "threshold_used": round(threshold, 2),
        "predicted_churn": predicted_churn,
        "risk_tier": risk_tier,
        "expected_monthly_revenue_risk": monthly_risk,
        "shap_drivers": shap_drivers,
        "rag": rag_out,
    }
