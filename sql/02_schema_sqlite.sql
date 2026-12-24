-- =============================================================================
-- Compatible Normalized 3NF Schema for SQLite (local zero-setup fallback)
-- Mirrors sql/01_schema_postgres.sql table-for-table and column-for-column.
-- =============================================================================

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id      TEXT PRIMARY KEY,
    gender           TEXT    NOT NULL CHECK (gender IN ('Male', 'Female')),
    senior_citizen   INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner          INTEGER NOT NULL CHECK (partner IN (0, 1)),
    dependents       INTEGER NOT NULL CHECK (dependents IN (0, 1)),
    created_at       TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customer_services (
    customer_id       TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service     INTEGER NOT NULL CHECK (phone_service IN (0, 1)),
    multiple_lines    TEXT    NOT NULL,
    internet_service  TEXT    NOT NULL,
    online_security   TEXT    NOT NULL,
    online_backup     TEXT    NOT NULL,
    device_protection TEXT    NOT NULL,
    tech_support      TEXT    NOT NULL,
    streaming_tv      TEXT    NOT NULL,
    streaming_movies  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS customer_billing (
    customer_id       TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months     INTEGER NOT NULL CHECK (tenure_months >= 0),
    tenure_cohort     TEXT    NOT NULL,
    contract_type     TEXT    NOT NULL,
    paperless_billing INTEGER NOT NULL CHECK (paperless_billing IN (0, 1)),
    payment_method    TEXT    NOT NULL,
    monthly_charges   REAL    NOT NULL CHECK (monthly_charges >= 0),
    total_charges     REAL    NOT NULL CHECK (total_charges >= 0)
);

CREATE TABLE IF NOT EXISTS churn_labels (
    customer_id  TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn        INTEGER NOT NULL CHECK (churn IN (0, 1)),
    dataset_tag  TEXT    NOT NULL DEFAULT 'IBM_Telco_v1',
    loaded_at    TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS prediction_logs (
    log_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id          TEXT,
    model_name           TEXT    NOT NULL,
    churn_probability    REAL    NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    threshold_used       REAL    NOT NULL CHECK (threshold_used BETWEEN 0 AND 1),
    predicted_churn      INTEGER NOT NULL CHECK (predicted_churn IN (0, 1)),
    risk_tier            TEXT    NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
    monthly_revenue_risk REAL    NOT NULL DEFAULT 0,
    top_shap_drivers     TEXT,
    rag_mode             TEXT    NOT NULL,
    cited_policies       TEXT,
    recommendation_text  TEXT,
    input_snapshot_json  TEXT,
    created_at           TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_billing_cohort   ON customer_billing (tenure_cohort);
CREATE INDEX IF NOT EXISTS idx_billing_contract ON customer_billing (contract_type);
CREATE INDEX IF NOT EXISTS idx_billing_payment  ON customer_billing (payment_method);
CREATE INDEX IF NOT EXISTS idx_services_net     ON customer_services (internet_service);
CREATE INDEX IF NOT EXISTS idx_churn_flag       ON churn_labels (churn);
CREATE INDEX IF NOT EXISTS idx_pred_logs_time   ON prediction_logs (created_at DESC);
