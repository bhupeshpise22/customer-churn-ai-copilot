"""SQL analytics module (JOINs, CTEs, Window Functions, Subqueries) + Matplotlib EDA."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import PLOTS_DIR
from src.db import get_dialect, query_df


def _bool_cond(column: str, value: bool = True) -> str:
    """Return dialect-safe boolean comparison for PostgreSQL and SQLite."""
    if get_dialect() == "postgresql":
        return f"{column}" if value else f"NOT {column}"
    return f"{column} = {1 if value else 0}"


def get_executive_kpis() -> dict[str, float | int]:
    """Query top-level churn & MRR KPIs via multi-table JOIN."""
    churn_true = _bool_cond("l.churn", True)
    sql = f"""
        SELECT
            COUNT(*) AS total_customers,
            SUM(CASE WHEN {churn_true} THEN 1 ELSE 0 END) AS churned_customers,
            ROUND(100.0 * AVG(CASE WHEN {churn_true} THEN 1.0 ELSE 0.0 END), 2) AS churn_rate_pct,
            ROUND(SUM(b.monthly_charges), 2) AS total_mrr,
            ROUND(SUM(CASE WHEN {churn_true} THEN b.monthly_charges ELSE 0 END), 2) AS churned_mrr,
            ROUND(AVG(b.monthly_charges), 2) AS avg_monthly_charges
        FROM customers c
        JOIN customer_billing b ON c.customer_id = b.customer_id
        JOIN churn_labels l     ON c.customer_id = l.customer_id
    """
    row = query_df(sql).iloc[0]
    return {
        "total_customers": int(row["total_customers"]),
        "churned_customers": int(row["churned_customers"]),
        "churn_rate_pct": float(row["churn_rate_pct"]),
        "total_mrr": float(row["total_mrr"]),
        "churned_mrr": float(row["churned_mrr"]),
        "avg_monthly_charges": float(row["avg_monthly_charges"]),
    }


def get_cohort_churn_analysis() -> pd.DataFrame:
    """Tenure cohort churn rate & cumulative revenue at risk (CTE + Window Functions)."""
    churn_true = _bool_cond("l.churn", True)
    sql = f"""
        WITH cohort_stats AS (
            SELECT
                b.tenure_cohort,
                COUNT(*) AS total_customers,
                SUM(CASE WHEN {churn_true} THEN 1 ELSE 0 END) AS churned_customers,
                ROUND(SUM(CASE WHEN {churn_true} THEN b.monthly_charges ELSE 0 END), 2) AS monthly_revenue_at_risk,
                ROUND(AVG(b.tenure_months), 1) AS avg_tenure_months,
                CASE b.tenure_cohort
                    WHEN '0-6m'   THEN 1
                    WHEN '7-12m'  THEN 2
                    WHEN '13-24m' THEN 3
                    WHEN '25-48m' THEN 4
                    ELSE 5
                END AS sort_order
            FROM customer_billing b
            JOIN churn_labels l ON b.customer_id = l.customer_id
            GROUP BY b.tenure_cohort
        )
        SELECT
            tenure_cohort,
            total_customers,
            churned_customers,
            ROUND(100.0 * churned_customers / NULLIF(total_customers, 0), 2) AS churn_rate_pct,
            monthly_revenue_at_risk,
            ROUND(100.0 * monthly_revenue_at_risk /
                  NULLIF(SUM(monthly_revenue_at_risk) OVER (), 0), 2) AS share_of_total_risk_pct,
            ROUND(SUM(monthly_revenue_at_risk) OVER (ORDER BY sort_order
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_mrr_at_risk,
            avg_tenure_months
        FROM cohort_stats
        ORDER BY sort_order
    """
    return query_df(sql)


def get_contract_internet_risk() -> pd.DataFrame:
    """Contract x Internet risk matrix (multi-table JOIN + RANK window function)."""
    churn_true = _bool_cond("l.churn", True)
    sql = f"""
        WITH segment_risk AS (
            SELECT
                b.contract_type,
                s.internet_service,
                COUNT(*) AS total_customers,
                SUM(CASE WHEN {churn_true} THEN 1 ELSE 0 END) AS churned_customers,
                ROUND(100.0 * AVG(CASE WHEN {churn_true} THEN 1.0 ELSE 0.0 END), 2) AS churn_rate_pct,
                ROUND(SUM(CASE WHEN {churn_true} THEN b.monthly_charges ELSE 0 END), 2) AS revenue_at_risk
            FROM customer_billing b
            JOIN customer_services s ON b.customer_id = s.customer_id
            JOIN churn_labels l      ON b.customer_id = l.customer_id
            GROUP BY b.contract_type, s.internet_service
        )
        SELECT
            contract_type,
            internet_service,
            total_customers,
            churned_customers,
            churn_rate_pct,
            revenue_at_risk,
            RANK() OVER (ORDER BY revenue_at_risk DESC) AS risk_rank
        FROM segment_risk
        ORDER BY risk_rank
    """
    return query_df(sql)


def get_payment_method_risk() -> pd.DataFrame:
    """Payment method churn vs global baseline (Subquery)."""
    churn_true = _bool_cond("l.churn", True)
    churn_global = _bool_cond("churn", True)
    sql = f"""
        SELECT
            b.payment_method,
            COUNT(*) AS total_customers,
            SUM(CASE WHEN {churn_true} THEN 1 ELSE 0 END) AS churned_customers,
            ROUND(100.0 * AVG(CASE WHEN {churn_true} THEN 1.0 ELSE 0.0 END), 2) AS churn_rate_pct,
            ROUND(
                100.0 * AVG(CASE WHEN {churn_true} THEN 1.0 ELSE 0.0 END) -
                (SELECT 100.0 * AVG(CASE WHEN {churn_global} THEN 1.0 ELSE 0.0 END) FROM churn_labels),
                2
            ) AS diff_vs_global_pct_pts,
            ROUND(SUM(CASE WHEN {churn_true} THEN b.monthly_charges ELSE 0 END), 2) AS revenue_at_risk
        FROM customer_billing b
        JOIN churn_labels l ON b.customer_id = l.customer_id
        GROUP BY b.payment_method
        ORDER BY churn_rate_pct DESC
    """
    return query_df(sql)


def get_active_high_value_targets(limit: int = 25) -> pd.DataFrame:
    """Active Month-to-month customers without TechSupport spending above cohort average."""
    churn_false = _bool_cond("l.churn", False)
    sql = f"""
        WITH active_high_value AS (
            SELECT
                c.customer_id,
                b.tenure_cohort,
                b.tenure_months,
                b.contract_type,
                s.internet_service,
                b.payment_method,
                b.monthly_charges,
                ROUND(AVG(b.monthly_charges) OVER (PARTITION BY b.tenure_cohort), 2) AS cohort_avg_charges
            FROM customers c
            JOIN customer_billing b  ON c.customer_id = b.customer_id
            JOIN customer_services s ON c.customer_id = s.customer_id
            JOIN churn_labels l      ON c.customer_id = l.customer_id
            WHERE {churn_false}
              AND b.contract_type = 'Month-to-month'
              AND s.tech_support = 'No'
        )
        SELECT
            customer_id,
            tenure_cohort,
            tenure_months,
            contract_type,
            internet_service,
            payment_method,
            monthly_charges,
            cohort_avg_charges,
            ROUND(monthly_charges - cohort_avg_charges, 2) AS delta_vs_cohort_avg
        FROM active_high_value
        WHERE monthly_charges > cohort_avg_charges
        ORDER BY monthly_charges DESC
        LIMIT :limit
    """
    return query_df(sql, {"limit": limit})


def get_customer_360() -> pd.DataFrame:
    """Load the full joined 360 customer table from the database."""
    sql = """
        SELECT
            c.customer_id AS "customerID",
            c.gender AS "gender",
            c.senior_citizen AS "SeniorCitizen",
            CASE WHEN c.partner = 1 OR c.partner IS TRUE THEN 'Yes' ELSE 'No' END AS "Partner",
            CASE WHEN c.dependents = 1 OR c.dependents IS TRUE THEN 'Yes' ELSE 'No' END AS "Dependents",
            CASE WHEN s.phone_service = 1 OR s.phone_service IS TRUE THEN 'Yes' ELSE 'No' END AS "PhoneService",
            s.multiple_lines AS "MultipleLines",
            s.internet_service AS "InternetService",
            s.online_security AS "OnlineSecurity",
            s.online_backup AS "OnlineBackup",
            s.device_protection AS "DeviceProtection",
            s.tech_support AS "TechSupport",
            s.streaming_tv AS "StreamingTV",
            s.streaming_movies AS "StreamingMovies",
            b.tenure_months AS "tenure",
            b.tenure_cohort AS "tenure_cohort",
            b.contract_type AS "Contract",
            CASE WHEN b.paperless_billing = 1 OR b.paperless_billing IS TRUE THEN 'Yes' ELSE 'No' END AS "PaperlessBilling",
            b.payment_method AS "PaymentMethod",
            b.monthly_charges AS "MonthlyCharges",
            b.total_charges AS "TotalCharges",
            CASE WHEN l.churn = 1 OR l.churn IS TRUE THEN 'Yes' ELSE 'No' END AS "Churn"
        FROM customers c
        JOIN customer_services s ON c.customer_id = s.customer_id
        JOIN customer_billing b  ON c.customer_id = b.customer_id
        JOIN churn_labels l      ON c.customer_id = l.customer_id
    """
    if get_dialect() == "sqlite":
        sql = sql.replace(" OR c.partner IS TRUE", "")
        sql = sql.replace(" OR c.dependents IS TRUE", "")
        sql = sql.replace(" OR s.phone_service IS TRUE", "")
        sql = sql.replace(" OR b.paperless_billing IS TRUE", "")
        sql = sql.replace(" OR l.churn IS TRUE", "")
    else:
        sql = sql.replace("c.partner = 1 OR ", "")
        sql = sql.replace("c.dependents = 1 OR ", "")
        sql = sql.replace("s.phone_service = 1 OR ", "")
        sql = sql.replace("b.paperless_billing = 1 OR ", "")
        sql = sql.replace("l.churn = 1 OR ", "")
    return query_df(sql)


def save_eda_matplotlib_charts() -> list[str]:
    """Generate and save Matplotlib EDA summary figures under artifacts/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cohort_df = get_cohort_churn_analysis()
    payment_df = get_payment_method_risk()
    saved = []

    # 1. Tenure cohort churn rate & revenue at risk
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    bars = ax1.bar(cohort_df["tenure_cohort"], cohort_df["churn_rate_pct"], color="#e05a47", alpha=0.88)
    ax1.set_title("Churn Rate (%) and Monthly Revenue at Risk by Tenure Cohort", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Tenure Cohort")
    ax1.set_ylabel("Churn Rate (%)", color="#b03a2e")
    ax1.set_ylim(0, max(cohort_df["churn_rate_pct"]) * 1.25)
    for bar, val in zip(bars, cohort_df["churn_rate_pct"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(cohort_df["tenure_cohort"], cohort_df["monthly_revenue_at_risk"], color="#1f618d", marker="o", linewidth=2.2)
    ax2.set_ylabel("Monthly Revenue at Risk ($)", color="#1f618d")
    fig.tight_layout()
    out1 = PLOTS_DIR / "eda_cohort_churn.png"
    fig.savefig(out1, dpi=140)
    plt.close(fig)
    saved.append(str(out1))

    # 2. Payment method churn vs global average
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#c0392b" if d > 0 else "#2e86c1" for d in payment_df["diff_vs_global_pct_pts"]]
    ax.barh(payment_df["payment_method"], payment_df["churn_rate_pct"], color=colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_title("Churn Rate by Payment Method", fontsize=12, fontweight="bold")
    ax.set_xlabel("Churn Rate (%)")
    for idx, val in enumerate(payment_df["churn_rate_pct"]):
        ax.text(val + 0.8, idx, f"{val:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    out2 = PLOTS_DIR / "eda_payment_churn.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    saved.append(str(out2))

    return saved


if __name__ == "__main__":
    print("Dialect:", get_dialect())
    print("KPIs:", get_executive_kpis())
    print("\nCohort churn:\n", get_cohort_churn_analysis())
    print("\nEDA plots saved:", save_eda_matplotlib_charts())
