-- =============================================================================
-- Normalized 3NF Schema for PostgreSQL
-- Customer Churn Intelligence & AI Retention Copilot
-- =============================================================================
-- Tables:
--   1. customers            (demographics & account identity)
--   2. customer_services    (phone, internet, security & streaming add-ons)
--   3. customer_billing     (contract, tenure, payment, charges)
--   4. churn_labels         (ground-truth target & load metadata)
--   5. prediction_logs      (audit trail of ML scores, SHAP drivers & RAG advice)
-- =============================================================================

CREATE TABLE IF NOT EXISTS customers (
    customer_id      VARCHAR(20) PRIMARY KEY,
    gender           VARCHAR(10) NOT NULL CHECK (gender IN ('Male', 'Female')),
    senior_citizen   SMALLINT    NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner          BOOLEAN     NOT NULL,
    dependents       BOOLEAN     NOT NULL,
    created_at       TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customer_services (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service     BOOLEAN     NOT NULL,
    multiple_lines    VARCHAR(25) NOT NULL,
    internet_service  VARCHAR(25) NOT NULL,
    online_security   VARCHAR(25) NOT NULL,
    online_backup     VARCHAR(25) NOT NULL,
    device_protection VARCHAR(25) NOT NULL,
    tech_support      VARCHAR(25) NOT NULL,
    streaming_tv      VARCHAR(25) NOT NULL,
    streaming_movies  VARCHAR(25) NOT NULL
);

CREATE TABLE IF NOT EXISTS customer_billing (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months     INTEGER       NOT NULL CHECK (tenure_months >= 0),
    tenure_cohort     VARCHAR(20)   NOT NULL,
    contract_type     VARCHAR(25)   NOT NULL,
    paperless_billing BOOLEAN       NOT NULL,
    payment_method    VARCHAR(40)   NOT NULL,
    monthly_charges   NUMERIC(10,2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges     NUMERIC(12,2) NOT NULL CHECK (total_charges >= 0)
);

CREATE TABLE IF NOT EXISTS churn_labels (
    customer_id  VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn        BOOLEAN     NOT NULL,
    dataset_tag  VARCHAR(40) NOT NULL DEFAULT 'IBM_Telco_v1',
    loaded_at    TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS prediction_logs (
    log_id               BIGSERIAL PRIMARY KEY,
    customer_id          VARCHAR(20),
    model_name           VARCHAR(60)   NOT NULL,
    churn_probability    NUMERIC(6,4)  NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    threshold_used       NUMERIC(5,3)  NOT NULL CHECK (threshold_used BETWEEN 0 AND 1),
    predicted_churn      BOOLEAN       NOT NULL,
    risk_tier            VARCHAR(15)   NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
    monthly_revenue_risk NUMERIC(10,2) NOT NULL DEFAULT 0,
    top_shap_drivers     TEXT,
    rag_mode             VARCHAR(30)   NOT NULL,
    cited_policies       TEXT,
    recommendation_text  TEXT,
    input_snapshot_json  TEXT,
    created_at           TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Helpful indexes for analytics and lookups
CREATE INDEX IF NOT EXISTS idx_billing_cohort   ON customer_billing (tenure_cohort);
CREATE INDEX IF NOT EXISTS idx_billing_contract ON customer_billing (contract_type);
CREATE INDEX IF NOT EXISTS idx_billing_payment  ON customer_billing (payment_method);
CREATE INDEX IF NOT EXISTS idx_services_net     ON customer_services (internet_service);
CREATE INDEX IF NOT EXISTS idx_churn_flag       ON churn_labels (churn);
CREATE INDEX IF NOT EXISTS idx_pred_logs_time   ON prediction_logs (created_at DESC);
