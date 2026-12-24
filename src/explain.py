"""SHAP explainability helper for customer-level churn drivers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR


def _clean_feature_name(raw_name: str) -> str:
    """Turn sklearn ColumnTransformer feature names into readable labels."""
    return (
        raw_name.replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .strip()
    )


def explain_customer(
    pipeline: Pipeline,
    customer_df: pd.DataFrame,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Return top_k SHAP contributors for a single-row customer DataFrame."""
    fe = pipeline.named_steps["feature_engineering"]
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    X_eng = fe.transform(customer_df)
    X_trans = pre.transform(X_eng)
    feature_names = list(pre.get_feature_names_out())

    if isinstance(clf, LogisticRegression):
        bg_path: Path = MODELS_DIR / "shap_background.npy"
        background = np.load(bg_path) if bg_path.exists() else X_trans
        explainer = shap.LinearExplainer(clf, background)
        raw_vals = explainer.shap_values(X_trans)
    else:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_trans)

    if isinstance(raw_vals, list):
        row_shap = np.asarray(raw_vals[1])[0]
    else:
        arr = np.asarray(raw_vals)
        row_shap = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    indices = np.argsort(np.abs(row_shap))[::-1][:top_k]
    drivers: list[dict[str, Any]] = []
    for i in indices:
        impact = float(row_shap[i])
        drivers.append(
            {
                "feature": _clean_feature_name(feature_names[i]),
                "shap_value": round(impact, 4),
                "abs_impact": round(abs(impact), 4),
                "direction": "Increases churn risk" if impact > 0 else "Reduces churn risk",
            }
        )
    return drivers
