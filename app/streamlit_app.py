"""Interactive Streamlit + Plotly Dashboard
Customer Churn Intelligence & AI Retention Copilot
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    get_active_high_value_targets,
    get_cohort_churn_analysis,
    get_contract_internet_risk,
    get_customer_360,
    get_executive_kpis,
    get_payment_method_risk,
)
from src.config import (
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    PLOTS_DIR,
    get_active_rag_provider,
)
from src.data_loader import RAW_FEATURE_COLUMNS
from src.db import fetch_recent_logs, get_dialect, init_schema, query_df
from src.etl_to_db import run_etl
from src.predictor import load_model_bundle, predict_and_advise

st.set_page_config(
    page_title="Customer Churn Intelligence & AI Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .risk-badge {
        display:inline-block; padding:4px 12px; border-radius:999px;
        font-weight:600; font-size:0.9rem; color:white;
    }
    .risk-high { background-color:#c0392b; }
    .risk-medium { background-color:#d68910; }
    .risk-low { background-color:#1e8449; }
    .small-muted { color:#6c757d; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=120)
def cached_kpis() -> dict:
    return get_executive_kpis()


@st.cache_data(ttl=120)
def cached_cohort() -> pd.DataFrame:
    return get_cohort_churn_analysis()


@st.cache_data(ttl=120)
def cached_contract_net() -> pd.DataFrame:
    return get_contract_internet_risk()


@st.cache_data(ttl=120)
def cached_payment() -> pd.DataFrame:
    return get_payment_method_risk()


@st.cache_data(ttl=120)
def cached_targets() -> pd.DataFrame:
    return get_active_high_value_targets(limit=25)


@st.cache_data(ttl=120)
def cached_customers() -> pd.DataFrame:
    return get_customer_360()


@st.cache_resource
def cached_model_meta() -> dict:
    _, meta = load_model_bundle()
    return meta


def render_sidebar() -> str:
    st.sidebar.title("Churn Intelligence")
    st.sidebar.caption("SQL Analytics • Explainable ML • Grounded RAG")

    page = st.sidebar.radio(
        "Navigate",
        [
            "1. Executive SQL Analytics",
            "2. ML Pipeline & SHAP Lab",
            "3. Predictor & AI Copilot",
            "4. Prediction Audit Logs",
        ],
    )

    st.sidebar.divider()
    dialect = get_dialect().upper()
    rag_status = get_active_rag_provider()["label"]
    st.sidebar.markdown(f"**DB Backend:** `{dialect}`")
    st.sidebar.markdown(f"**RAG Mode:** `{rag_status}`")
    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        st.sidebar.markdown(f"**Active Model:** `{meta['best_model']}`")
        st.sidebar.markdown(f"**Tuned Threshold:** `{meta['tuned_threshold']:.2f}`")
    st.sidebar.divider()
    st.sidebar.caption("Built with Python, PostgreSQL schema, Scikit-learn, SHAP, LangChain, Hugging Face, FAISS & Streamlit.")
    return page


def render_analytics_page() -> None:
    st.title("Executive Churn & Revenue-at-Risk Analytics")
    st.caption("Live metrics computed directly via normalized 3NF SQL queries (JOINs, CTEs, Window Functions, Subqueries).")

    kpis = cached_kpis()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{kpis['total_customers']:,}")
    c2.metric("Churned Customers", f"{kpis['churned_customers']:,}")
    c3.metric("Churn Rate", f"{kpis['churn_rate_pct']:.2f}%")
    c4.metric("Total MRR", f"${kpis['total_mrr']:,.0f}")
    c5.metric("Churned MRR at Risk", f"${kpis['churned_mrr']:,.0f}")

    st.divider()
    left, right = st.columns(2)

    cohort_df = cached_cohort()
    with left:
        st.subheader("Tenure Cohort Churn & Revenue at Risk")
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=cohort_df["tenure_cohort"],
                y=cohort_df["churn_rate_pct"],
                name="Churn Rate (%)",
                marker_color="#e05a47",
                text=[f"{v:.1f}%" for v in cohort_df["churn_rate_pct"]],
                textposition="inside",
                textfont=dict(color="white", size=11),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=cohort_df["tenure_cohort"],
                y=cohort_df["monthly_revenue_at_risk"],
                name="Monthly Revenue at Risk ($)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#1f618d", width=3),
                marker=dict(size=8),
            )
        )
        fig.update_layout(
            height=390,
            yaxis=dict(title="Churn Rate (%)", range=[0, max(cohort_df["churn_rate_pct"]) * 1.25]),
            yaxis2=dict(
                title="MRR at Risk ($)",
                overlaying="y",
                side="right",
                range=[0, max(cohort_df["monthly_revenue_at_risk"]) * 1.22],
            ),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    payment_df = cached_payment()
    with right:
        st.subheader("Payment Method Churn vs. Global Average")
        fig_pay = px.bar(
            payment_df,
            x="churn_rate_pct",
            y="payment_method",
            orientation="h",
            color="diff_vs_global_pct_pts",
            color_continuous_scale=["#2e86c1", "#f4d03f", "#c0392b"],
            text="churn_rate_pct",
            labels={
                "churn_rate_pct": "Churn Rate (%)",
                "payment_method": "",
                "diff_vs_global_pct_pts": "vs Global (% pts)",
            },
        )
        fig_pay.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig_pay.update_layout(
            height=390,
            xaxis=dict(range=[0, max(payment_df["churn_rate_pct"]) * 1.25]),
            yaxis=dict(autorange="reversed"),
            margin=dict(t=30, b=30, r=20),
        )
        st.plotly_chart(fig_pay, use_container_width=True)

    st.subheader("Contract × Internet Service Risk Matrix (Ranked by Revenue at Risk)")
    seg_df = cached_contract_net()
    col_a, col_b = st.columns([1.2, 1.0])
    with col_a:
        pivot = seg_df.pivot(index="contract_type", columns="internet_service", values="churn_rate_pct")
        fig_hm = px.imshow(
            pivot,
            text_auto=".1f",
            color_continuous_scale="RdYlGn_r",
            labels=dict(color="Churn %"),
            aspect="auto",
        )
        fig_hm.update_layout(height=320, margin=dict(t=20, b=20))
        st.plotly_chart(fig_hm, use_container_width=True)
    with col_b:
        st.dataframe(seg_df, use_container_width=True, hide_index=True, height=320)

    with st.expander("Cohort Breakdown Table (CTE + Running Cumulative Window Function)"):
        st.dataframe(cohort_df, use_container_width=True, hide_index=True)

    st.subheader("Proactive Targets: Active Month-to-Month Customers Above Cohort Avg Spend")
    st.dataframe(cached_targets(), use_container_width=True, hide_index=True)


def render_ml_page() -> None:
    st.title("Leak-Free ML Pipeline & SHAP Explainability")
    if not MODEL_METADATA_PATH.exists():
        st.error("Model artifacts missing. Run `python -m src.train_ml` first.")
        return

    meta = cached_model_meta()
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH)

    m1, m2, m3, m4 = st.columns(4)
    tuned = meta["test_metrics_at_tuned_threshold"]
    m1.metric("Selected Best Model", meta["best_model"])
    m2.metric("Held-Out ROC-AUC", f"{tuned['roc_auc']:.4f}")
    m3.metric("Held-Out PR-AUC", f"{tuned['pr_auc']:.4f}")
    m4.metric("Tuned Threshold (F2)", f"{meta['tuned_threshold']:.2f}")

    st.info(
        f"**Leakage Prevention:** `{meta['cv_strategy']}` | "
        f"Preprocessing (`Imputer`, `Scaler`, `OneHotEncoder`) & balanced weighting fit strictly inside each fold. "
        f"Threshold tuned on **out-of-fold training probabilities** (never on the held-out test set)."
    )

    st.subheader("Model Comparison (5-Fold CV vs. Held-Out Test Set)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Impact of Threshold Tuning (Default 0.50 vs. Tuned F2 Threshold)")
    def_m = meta["test_metrics_at_0_50"]
    compare_thr = pd.DataFrame(
        [
            {"Setting": "Default (0.50)", **def_m},
            {
                "Setting": f"Tuned ({meta['tuned_threshold']:.2f})",
                "roc_auc": tuned["roc_auc"],
                "pr_auc": tuned["pr_auc"],
                "precision": tuned["precision"],
                "recall": tuned["recall"],
                "f1": tuned["f1"],
                "f2": tuned["f2"],
            },
        ]
    )
    st.dataframe(compare_thr, use_container_width=True, hide_index=True)

    st.subheader("Global Churn Drivers (Top 15 Mean |SHAP|)")
    shap_df = pd.DataFrame(meta["global_shap_top_15"]).sort_values("mean_abs_shap", ascending=True)
    fig_shap = px.bar(
        shap_df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale="Blues",
        labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": ""},
    )
    fig_shap.update_layout(height=460, showlegend=False, coloraxis_showscale=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig_shap, use_container_width=True)

    st.subheader("Diagnostic Plots (Matplotlib Artifacts)")
    p1, p2 = st.columns(2)
    roc_path = PLOTS_DIR / "model_roc_pr_curves.png"
    thr_path = PLOTS_DIR / "model_threshold_tuning.png"
    cm_path = PLOTS_DIR / "model_confusion_matrix.png"
    if roc_path.exists():
        st.image(str(roc_path), caption="ROC & Precision-Recall Curves (Held-Out Test Set)", use_container_width=True)
    with p1:
        if thr_path.exists():
            st.image(str(thr_path), caption="Out-of-Fold Threshold Tuning Curve", use_container_width=True)
    with p2:
        if cm_path.exists():
            st.image(str(cm_path), caption="Held-Out Confusion Matrix at Tuned Threshold", use_container_width=True)


def _render_gauge(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": "Predicted Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#c0392b" if probability >= threshold else "#1e8449"},
                "steps": [
                    {"range": [0, 25], "color": "#d4efdf"},
                    {"range": [25, 55], "color": "#fcf3cf"},
                    {"range": [55, 100], "color": "#f5b7b1"},
                ],
                "threshold": {
                    "line": {"color": "#1b2631", "width": 4},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=45, b=10, l=25, r=25))
    return fig


def render_copilot_page() -> None:
    st.title("Customer Churn Predictor & AI Retention Copilot")
    st.caption("Combines ML probability + customer-level SHAP drivers + FAISS/LangChain policy RAG with mandatory citations.")

    meta = cached_model_meta()
    customers_df = cached_customers()

    source_mode = st.radio(
        "Input Source",
        ["Load Existing Customer from DB", "Custom Customer Simulation"],
        horizontal=True,
    )

    defaults = customers_df.iloc[0].to_dict()
    selected_id = "CUSTOM-INPUT"

    if source_mode == "Load Existing Customer from DB":
        high_risk_preview = customers_df[
            (customers_df["Contract"] == "Month-to-month") & (customers_df["tenure"] <= 12)
        ]["customerID"].head(100).tolist()
        all_ids = high_risk_preview + [
            cid for cid in customers_df["customerID"].head(300).tolist() if cid not in high_risk_preview
        ]
        chosen = st.selectbox("Select Customer ID (early M2M accounts listed first)", all_ids)
        defaults = customers_df[customers_df["customerID"] == chosen].iloc[0].to_dict()
        selected_id = str(chosen)

    with st.form("churn_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"], index=0 if defaults["gender"] == "Female" else 1)
            senior = st.selectbox("Senior Citizen", [0, 1], index=int(defaults["SeniorCitizen"]))
            partner = st.selectbox("Partner", ["Yes", "No"], index=0 if defaults["Partner"] == "Yes" else 1)
            dependents = st.selectbox("Dependents", ["Yes", "No"], index=0 if defaults["Dependents"] == "Yes" else 1)
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=int(defaults["tenure"]))
        with c2:
            phone = st.selectbox("Phone Service", ["Yes", "No"], index=0 if defaults["PhoneService"] == "Yes" else 1)
            multi_opts = ["No", "Yes", "No phone service"]
            multi = st.selectbox("Multiple Lines", multi_opts, index=multi_opts.index(defaults["MultipleLines"]))
            net_opts = ["Fiber optic", "DSL", "No"]
            internet = st.selectbox("Internet Service", net_opts, index=net_opts.index(defaults["InternetService"]))
            yn_net = ["No", "Yes", "No internet service"]
            sec = st.selectbox("Online Security", yn_net, index=yn_net.index(defaults["OnlineSecurity"]))
            backup = st.selectbox("Online Backup", yn_net, index=yn_net.index(defaults["OnlineBackup"]))
        with c3:
            dev_prot = st.selectbox("Device Protection", yn_net, index=yn_net.index(defaults["DeviceProtection"]))
            tech = st.selectbox("Tech Support", yn_net, index=yn_net.index(defaults["TechSupport"]))
            tv = st.selectbox("Streaming TV", yn_net, index=yn_net.index(defaults["StreamingTV"]))
            movies = st.selectbox("Streaming Movies", yn_net, index=yn_net.index(defaults["StreamingMovies"]))
        with c4:
            cont_opts = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox("Contract", cont_opts, index=cont_opts.index(defaults["Contract"]))
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if defaults["PaperlessBilling"] == "Yes" else 1)
            pay_opts = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            payment = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(defaults["PaymentMethod"]))
            monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=250.0, value=float(defaults["MonthlyCharges"]), step=1.0)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=float(defaults["TotalCharges"]), step=10.0)

        q_col, t_col = st.columns([2.2, 1.0])
        user_question = q_col.text_input(
            "Optional Agent Question for RAG Copilot",
            placeholder="e.g., Customer says bill is too high on Fiber optic — what compliant offer can I pitch?",
        )
        thr_override = t_col.slider(
            "Decision Threshold",
            min_value=0.15,
            max_value=0.80,
            value=float(meta["tuned_threshold"]),
            step=0.01,
        )
        submitted = st.form_submit_button("Predict Churn & Generate AI Retention Plan", type="primary", use_container_width=True)

    if submitted:
        customer_payload = {
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone,
            "MultipleLines": multi,
            "InternetService": internet,
            "OnlineSecurity": sec,
            "OnlineBackup": backup,
            "DeviceProtection": dev_prot,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
        }
        with st.spinner("Scoring customer, computing SHAP drivers, and retrieving retention policies via FAISS..."):
            result = predict_and_advise(
                customer_payload,
                customer_id=selected_id,
                user_question=user_question,
                threshold_override=thr_override,
                persist_to_db=True,
            )

        tier = result["risk_tier"]
        badge_cls = f"risk-{tier.lower()}"
        top_l, top_r = st.columns([1.0, 1.4])
        with top_l:
            st.plotly_chart(_render_gauge(result["churn_probability"], result["threshold_used"]), use_container_width=True)
            st.markdown(
                f"<div style='text-align:center;'>"
                f"<span class='risk-badge {badge_cls}'>{tier} Risk</span> "
                f"&nbsp;|&nbsp; <b>Expected Monthly Risk:</b> ${result['expected_monthly_revenue_risk']:.2f} "
                f"&nbsp;|&nbsp; <b>Logged to {get_dialect().upper()}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with top_r:
            st.subheader("Why This Prediction? (Customer-Level SHAP Drivers)")
            drv_df = pd.DataFrame(result["shap_drivers"]).sort_values("shap_value", ascending=True)
            fig_drv = px.bar(
                drv_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "Increases churn risk": "#c0392b",
                    "Reduces churn risk": "#1e8449",
                },
                labels={"shap_value": "SHAP Impact", "feature": ""},
            )
            fig_drv.update_layout(height=300, margin=dict(t=15, b=20), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig_drv, use_container_width=True)

        st.divider()
        rag = result["rag"]
        st.subheader(f"AI Retention Copilot Guidance (`{rag['mode']}`)")
        st.markdown(rag["recommendation"])
        if rag["cited_policies"]:
            st.success("Cited Policy IDs: " + ", ".join(rag["cited_policies"]))

        with st.expander("View Retrieved Policy Chunks from FAISS Vector Store"):
            for i, d in enumerate(rag["retrieved_docs"], start=1):
                st.markdown(f"**{i}. `{d['policy_id']}` — _{d['source']}_**")
                st.caption(d["excerpt"])


def render_logs_page() -> None:
    st.title("Prediction & Recommendation Audit Logs")
    st.caption(f"Persisted in `{get_dialect().upper()}` table `prediction_logs`.")

    logs_df = fetch_recent_logs(limit=100)
    if logs_df.empty:
        st.info("No prediction logs yet. Go to **3. Predictor & AI Copilot** and run your first prediction!")
        return

    display_cols = [
        "log_id",
        "created_at",
        "customer_id",
        "model_name",
        "churn_probability",
        "threshold_used",
        "risk_tier",
        "monthly_revenue_risk",
        "rag_mode",
        "cited_policies",
    ]
    st.dataframe(logs_df[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = logs_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Audit Logs CSV", data=csv_bytes, file_name="churn_prediction_logs.csv", mime="text/csv")

    with st.expander("Inspect Latest Logged Recommendation"):
        latest = logs_df.iloc[0]
        st.markdown(f"**Customer:** `{latest['customer_id']}` | **Risk Tier:** `{latest['risk_tier']}` | **Cited:** `{latest['cited_policies']}`")
        st.markdown(latest["recommendation_text"])


@st.cache_resource(show_spinner="Initializing database and model artifacts...")
def ensure_runtime_ready() -> bool:
    """Auto-bootstrap DB schema/data and model artifact on fresh cloud deploys."""
    init_schema()
    row_count = int(query_df("SELECT COUNT(*) AS cnt FROM customers").iloc[0]["cnt"])
    if row_count == 0:
        run_etl(reload_data=False)
    needs_train = not MODEL_PIPELINE_PATH.exists() or not MODEL_METADATA_PATH.exists()
    if not needs_train:
        try:
            load_model_bundle()
        except Exception:
            needs_train = True
    if needs_train:
        from src.train_ml import train_and_evaluate

        train_and_evaluate()
    return True


def main() -> None:
    ensure_runtime_ready()
    page = render_sidebar()
    if page.startswith("1."):
        render_analytics_page()
    elif page.startswith("2."):
        render_ml_page()
    elif page.startswith("3."):
        render_copilot_page()
    else:
        render_logs_page()


if __name__ == "__main__":
    main()
