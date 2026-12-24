-- =============================================================================
-- Analytical SQL Queries (Pure PostgreSQL Syntax)
-- Demonstrates: JOINs, CTEs, Window Functions, Subqueries, Aggregations
-- Note: src/analytics.py adapts boolean literals automatically when running
--       against the local SQLite fallback.
-- =============================================================================

-- 1. Executive KPI Summary (JOIN + Conditional Aggregation)
SELECT
    COUNT(*)                                                                  AS total_customers,
    SUM(CASE WHEN l.churn THEN 1 ELSE 0 END)                                  AS churned_customers,
    ROUND(100.0 * AVG(CASE WHEN l.churn THEN 1.0 ELSE 0.0 END), 2)            AS churn_rate_pct,
    ROUND(SUM(b.monthly_charges), 2)                                          AS total_mrr,
    ROUND(SUM(CASE WHEN l.churn THEN b.monthly_charges ELSE 0 END), 2)        AS churned_mrr,
    ROUND(AVG(b.monthly_charges), 2)                                          AS avg_monthly_charges
FROM customers c
JOIN customer_billing b ON c.customer_id = b.customer_id
JOIN churn_labels l     ON c.customer_id = l.customer_id;

-- 2. Tenure Cohort Churn & Cumulative Revenue Share (CTE + Window Functions)
WITH cohort_stats AS (
    SELECT
        b.tenure_cohort,
        COUNT(*)                                                              AS total_customers,
        SUM(CASE WHEN l.churn THEN 1 ELSE 0 END)                              AS churned_customers,
        ROUND(SUM(CASE WHEN l.churn THEN b.monthly_charges ELSE 0 END), 2)    AS monthly_revenue_at_risk,
        ROUND(AVG(b.tenure_months), 1)                                        AS avg_tenure_months,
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
    ROUND(100.0 * churned_customers / NULLIF(total_customers, 0), 2)          AS churn_rate_pct,
    monthly_revenue_at_risk,
    ROUND(100.0 * monthly_revenue_at_risk /
          NULLIF(SUM(monthly_revenue_at_risk) OVER (), 0), 2)                 AS share_of_total_risk_pct,
    ROUND(SUM(monthly_revenue_at_risk) OVER (ORDER BY sort_order
          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2)               AS cumulative_mrr_at_risk
FROM cohort_stats
ORDER BY sort_order;

-- 3. Contract x Internet Service Risk Matrix (Multi-table JOIN + RANK Window)
WITH segment_risk AS (
    SELECT
        b.contract_type,
        s.internet_service,
        COUNT(*)                                                              AS total_customers,
        SUM(CASE WHEN l.churn THEN 1 ELSE 0 END)                              AS churned_customers,
        ROUND(100.0 * AVG(CASE WHEN l.churn THEN 1.0 ELSE 0.0 END), 2)        AS churn_rate_pct,
        ROUND(SUM(CASE WHEN l.churn THEN b.monthly_charges ELSE 0 END), 2)    AS revenue_at_risk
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
ORDER BY risk_rank;

-- 4. Payment Method Churn & Deviation From Global Average (Subquery)
SELECT
    b.payment_method,
    COUNT(*)                                                                  AS total_customers,
    SUM(CASE WHEN l.churn THEN 1 ELSE 0 END)                                  AS churned_customers,
    ROUND(100.0 * AVG(CASE WHEN l.churn THEN 1.0 ELSE 0.0 END), 2)            AS churn_rate_pct,
    ROUND(
        100.0 * AVG(CASE WHEN l.churn THEN 1.0 ELSE 0.0 END) -
        (SELECT 100.0 * AVG(CASE WHEN churn THEN 1.0 ELSE 0.0 END) FROM churn_labels),
        2
    )                                                                         AS diff_vs_global_pct_pts,
    ROUND(SUM(CASE WHEN l.churn THEN b.monthly_charges ELSE 0 END), 2)        AS revenue_at_risk
FROM customer_billing b
JOIN churn_labels l ON b.customer_id = l.customer_id
GROUP BY b.payment_method
ORDER BY churn_rate_pct DESC;

-- 5. Active High-Value Month-to-Month Customers Above Cohort Avg (CTE + Window)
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
    WHERE NOT l.churn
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
LIMIT 25;
