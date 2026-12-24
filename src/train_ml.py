"""Leak-free ML training pipeline with Stratified K-Fold CV, imbalance handling,
out-of-fold threshold tuning, held-out evaluation, and SHAP/Matplotlib artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    CLEAN_DATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    PLOTS_DIR,
    RANDOM_STATE,
)
from src.data_loader import RAW_FEATURE_COLUMNS, engineer_features, load_and_clean

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "addon_count",
    "avg_monthly_spend",
    "charge_delta_ratio",
    "is_auto_pay",
    "is_fiber_no_support",
    "is_new_m2m",
    "charges_per_addon",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
]


def _make_preprocessor() -> ColumnTransformer:
    """Build preprocessing ColumnTransformer (fit strictly inside training folds)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _build_pipeline(model_name: str) -> Pipeline:
    """Create a complete leak-free sklearn Pipeline for a given model name."""
    if model_name == "Logistic Regression":
        clf = LogisticRegression(
            class_weight="balanced",
            C=0.5,
            max_iter=1500,
            random_state=RANDOM_STATE,
        )
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=260,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "Gradient Boosting":
        clf = GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(engineer_features, validate=False),
            ),
            ("preprocessor", _make_preprocessor()),
            ("classifier", clf),
        ]
    )


def _fit_pipeline(pipe: Pipeline, model_name: str, X_tr: pd.DataFrame, y_tr: np.ndarray) -> Pipeline:
    """Fit pipeline with balanced sample weights for GradientBoosting."""
    if model_name == "Gradient Boosting":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        pipe.fit(X_tr, y_tr, classifier__sample_weight=sw)
    else:
        pipe.fit(X_tr, y_tr)
    return pipe


def tune_threshold_f2(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Scan thresholds on OOF probabilities to maximize F2-score (favors Recall)."""
    rows = []
    for thr in np.arange(0.15, 0.81, 0.01):
        preds = (y_proba >= thr).astype(int)
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "f2": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)),
            }
        )
    df_curve = pd.DataFrame(rows)
    best_row = df_curve.sort_values(by=["f2", "recall"], ascending=False).iloc[0]
    return float(best_row["threshold"]), df_curve


def _extract_shap_matrix(model, X_transformed: np.ndarray) -> np.ndarray:
    """Compute positive-class SHAP values safely across sklearn model families."""
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_transformed)
        vals = explainer.shap_values(X_transformed)
    else:
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_transformed)

    if isinstance(vals, list):
        return np.asarray(vals[1])
    arr = np.asarray(vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _save_training_plots(
    best_name: str,
    y_test: np.ndarray,
    test_proba_by_model: dict[str, np.ndarray],
    best_threshold: float,
    thr_curve: pd.DataFrame,
    shap_values: np.ndarray,
    feature_names: list[str],
) -> None:
    """Save ROC, PR, threshold tuning, confusion matrix, and SHAP global plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, proba in test_proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=2)

        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap_val = average_precision_score(y_test, proba)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})", linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curve (Held-Out Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Precision-Recall Curve (Held-Out Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_roc_pr_curves.png", dpi=140)
    plt.close(fig)

    # 2. Threshold tuning curve
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(thr_curve["threshold"], thr_curve["precision"], label="Precision", linewidth=2)
    ax.plot(thr_curve["threshold"], thr_curve["recall"], label="Recall", linewidth=2)
    ax.plot(thr_curve["threshold"], thr_curve["f1"], label="F1", linestyle="--")
    ax.plot(thr_curve["threshold"], thr_curve["f2"], label="F2 (Optimization Target)", linewidth=2.4)
    ax.axvline(best_threshold, color="#c0392b", linestyle=":", linewidth=2, label=f"Selected Threshold = {best_threshold:.2f}")
    ax.set_title(f"Out-of-Fold Threshold Tuning ({best_name})", fontweight="bold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_threshold_tuning.png", dpi=140)
    plt.close(fig)

    # 3. Confusion Matrix (held-out test set at tuned threshold)
    y_pred = (test_proba_by_model[best_name] >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retain (0)", "Churn (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test Confusion Matrix (thr={best_threshold:.2f})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 4. Global SHAP bar importance (top 15)
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    labels = [feature_names[i].replace("num__", "").replace("cat__", "") for i in top_idx]
    ax.barh(labels, mean_abs[top_idx], color="#2874a6", alpha=0.9)
    ax.set_title(f"Top 15 Global Churn Drivers (Mean |SHAP| — {best_name})", fontweight="bold")
    ax.set_xlabel("Mean |SHAP value| (Impact on Churn Log-Odds / Probability)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_global_importance.png", dpi=140)
    plt.close(fig)


def train_and_evaluate() -> dict:
    """Run full leak-free training, CV comparison, threshold tuning & persistence."""
    if CLEAN_DATA_PATH.exists():
        df = pd.read_csv(CLEAN_DATA_PATH)
    else:
        df, _ = load_and_clean(save=True)

    X = df[RAW_FEATURE_COLUMNS].copy()
    y = df["Churn_Flag"].astype(int).to_numpy()

    # Step 1: Hold out 20% strictly before ANY fitting or threshold tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_names = ["Logistic Regression", "Random Forest", "Gradient Boosting"]

    comparison_rows = []
    oof_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}

    for name in model_names:
        oof = np.zeros(len(X_train), dtype=float)
        fold_aucs, fold_aps = [], []

        for tr_idx, va_idx in cv.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_tr, y_va = y_train[tr_idx], y_train[va_idx]

            pipe = _build_pipeline(name)
            _fit_pipeline(pipe, name, X_tr, y_tr)
            va_proba = pipe.predict_proba(X_va)[:, 1]
            oof[va_idx] = va_proba
            fold_aucs.append(roc_auc_score(y_va, va_proba))
            fold_aps.append(average_precision_score(y_va, va_proba))

        oof_probas[name] = oof

        # Refit on full training split to evaluate held-out test set
        full_pipe = _build_pipeline(name)
        _fit_pipeline(full_pipe, name, X_train, y_train)
        te_proba = full_pipe.predict_proba(X_test)[:, 1]
        test_probas[name] = te_proba

        default_pred = (te_proba >= 0.50).astype(int)
        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(np.mean(fold_aucs)), 4),
                "cv_roc_auc_std": round(float(np.std(fold_aucs)), 4),
                "cv_pr_auc_mean": round(float(np.mean(fold_aps)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, te_proba)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, te_proba)), 4),
                "test_precision_at_0_50": round(float(precision_score(y_test, default_pred, zero_division=0)), 4),
                "test_recall_at_0_50": round(float(recall_score(y_test, default_pred, zero_division=0)), 4),
                "test_f1_at_0_50": round(float(f1_score(y_test, default_pred, zero_division=0)), 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["cv_roc_auc_mean", "cv_pr_auc_mean"], ascending=False
    ).reset_index(drop=True)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_name = str(comparison_df.iloc[0]["model"])
    best_threshold, thr_curve = tune_threshold_f2(y_train, oof_probas[best_name])

    # Refit winning pipeline on full training set and save
    best_pipeline = _build_pipeline(best_name)
    _fit_pipeline(best_pipeline, best_name, X_train, y_train)
    joblib.dump(best_pipeline, MODEL_PIPELINE_PATH)

    # Final held-out test metrics at BOTH 0.50 default and tuned F2 threshold
    best_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_default = (best_test_proba >= 0.50).astype(int)
    y_test_tuned = (best_test_proba >= best_threshold).astype(int)

    # Compute global SHAP values on a representative test sample (max 400 rows for speed)
    pre = best_pipeline.named_steps["preprocessor"]
    clf = best_pipeline.named_steps["classifier"]
    X_test_eng = best_pipeline.named_steps["feature_engineering"].transform(X_test)
    X_test_trans = pre.transform(X_test_eng)
    feature_names = list(pre.get_feature_names_out())

    rng = np.random.RandomState(RANDOM_STATE)
    sample_size = min(400, X_test_trans.shape[0])
    sample_idx = rng.choice(X_test_trans.shape[0], size=sample_size, replace=False)
    shap_sample = _extract_shap_matrix(clf, X_test_trans[sample_idx])

    # Save global top 15 feature importance values for dashboard display
    mean_abs_shap = np.abs(shap_sample).mean(axis=0)
    order = np.argsort(mean_abs_shap)[::-1][:15]
    global_importance = [
        {
            "feature": feature_names[i].replace("num__", "").replace("cat__", ""),
            "mean_abs_shap": round(float(mean_abs_shap[i]), 4),
        }
        for i in order
    ]

    _save_training_plots(
        best_name=best_name,
        y_test=y_test,
        test_proba_by_model=test_probas,
        best_threshold=best_threshold,
        thr_curve=thr_curve,
        shap_values=shap_sample,
        feature_names=feature_names,
    )

    # Save small background matrix for LinearExplainer at inference time
    bg_idx = rng.choice(X_test_trans.shape[0], size=min(120, X_test_trans.shape[0]), replace=False)
    bg_path = MODEL_PIPELINE_PATH.parent / "shap_background.npy"
    np.save(bg_path, X_test_trans[bg_idx])

    metadata = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate_pct": round(float(y.mean() * 100), 2),
        "cv_strategy": "5-fold StratifiedKFold",
        "imbalance_strategy": "class_weight='balanced' (balanced_subsample for RF; sample_weight for GB)",
        "threshold_strategy": "OOF F2-score maximization (prioritizes Recall)",
        "tuned_threshold": round(float(best_threshold), 2),
        "risk_tiers": {
            "low_below": round(max(0.20, float(best_threshold) * 0.70), 2),
            "high_at_or_above": round(max(float(best_threshold) + 0.15, 0.55), 2),
        },
        "test_metrics_at_0_50": {
            "roc_auc": round(float(roc_auc_score(y_test, best_test_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, best_test_proba)), 4),
            "precision": round(float(precision_score(y_test, y_test_default, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_test_default, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_test_default, zero_division=0)), 4),
            "f2": round(float(fbeta_score(y_test, y_test_default, beta=2.0, zero_division=0)), 4),
        },
        "test_metrics_at_tuned_threshold": {
            "threshold": round(float(best_threshold), 2),
            "roc_auc": round(float(roc_auc_score(y_test, best_test_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, best_test_proba)), 4),
            "precision": round(float(precision_score(y_test, y_test_tuned, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_test_tuned, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_test_tuned, zero_division=0)), 4),
            "f2": round(float(fbeta_score(y_test, y_test_tuned, beta=2.0, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_test_tuned).tolist(),
        },
        "global_shap_top_15": global_importance,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print("Best model:", meta["best_model"])
    print("Tuned threshold:", meta["tuned_threshold"])
    print("Test metrics @0.50:", meta["test_metrics_at_0_50"])
    print("Test metrics @tuned:", meta["test_metrics_at_tuned_threshold"])
    sys.exit(0)
