-- =============================================================================
-- Reusable Analytical Views for PostgreSQL
-- =============================================================================

CREATE OR REPLACE VIEW vw_customer_360 AS
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    s.phone_service,
    s.multiple_lines,
    s.internet_service,
    s.online_security,
    s.online_backup,
    s.device_protection,
    s.tech_support,
    s.streaming_tv,
    s.streaming_movies,
    b.tenure_months,
    b.tenure_cohort,
    b.contract_type,
    b.paperless_billing,
    b.payment_method,
    b.monthly_charges,
    b.total_charges,
    l.churn
FROM customers c
JOIN customer_services s ON c.customer_id = s.customer_id
JOIN customer_billing  b ON c.customer_id = b.customer_id
JOIN churn_labels      l ON c.customer_id = l.customer_id;

CREATE OR REPLACE VIEW vw_cohort_revenue_risk AS
SELECT
    tenure_cohort,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * AVG(CASE WHEN churn THEN 1.0 ELSE 0.0 END), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churn THEN monthly_charges ELSE 0 END), 2) AS monthly_revenue_at_risk
FROM vw_customer_360
GROUP BY tenure_cohort;
