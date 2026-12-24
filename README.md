# Customer Churn Intelligence & AI Retention Copilot

[![Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-ai-copilot-3yuruyxdvqbs5gf4chuzru.streamlit.app/)

**[Live Demo](https://customer-churn-ai-copilot-3yuruyxdvqbs5gf4chuzru.streamlit.app/)** | **[GitHub Repo](https://github.com/bhupeshpise22/customer-churn-ai-copilot)**

An end-to-end **Data Analytics + Explainable Machine Learning + Policy-Grounded RAG** project built on the **IBM Telco Customer Churn** dataset (7,043 records).

## Architecture

```mermaid
flowchart LR
    A["IBM Telco CSV (7,043 rows)"] --> B["Pandas / NumPy Cleaning"]
    B --> C["Normalized 3NF DB (PostgreSQL / SQLite fallback)"]
    C --> D["SQL Analytics: JOINs, CTEs, Window Functions, Subqueries"]
    C --> E["Leak-Free Scikit-learn Pipeline"]
    E --> F["5-Fold Stratified CV + OOF F2 Threshold Tuning"]
    F --> G["SHAP Customer-Level Churn Drivers"]
    H["Retention Policies (Markdown)"] --> I["LangChain + all-MiniLM-L6-v2 + FAISS"]
    G --> J["RAG Retention Copilot (OpenAI / Groq / Gemini 3 Flash + Fallback)"]
    I --> J
    D --> K["Streamlit + Plotly Interactive Dashboard"]
    J --> K
    K --> L["prediction_logs Audit Table"]
```

## Key Features

1. **Normalized 3NF SQL Layer (`sql/` & `src/etl_to_db.py`)**
   - Splits raw records into `customers`, `customer_services`, `customer_billing`, `churn_labels`, and `prediction_logs`.
   - Analytical SQL queries use **JOINs, CTEs, Window Functions (`OVER()`, `RANK()`, running cumulative sum), and Subqueries** to measure cohort churn and revenue at risk.
   - Pure PostgreSQL DDL (`sql/01_schema_postgres.sql`), views (`sql/04_views_postgres.sql`), and queries (`sql/03_analytics_queries.sql`). Automatically falls back to an identical SQLite schema when `DATABASE_URL` is blank.

2. **Leak-Free ML & Explainability (`src/train_ml.py` & `src/explain.py`)**
   - Holds out a stratified 20% test set **before** any fitting or tuning.
   - Compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** using 5-fold `StratifiedKFold` CV.
   - Stateless row-level feature engineering (`addon_count`, `avg_monthly_spend`, `charge_delta_ratio`, `is_auto_pay`, `is_fiber_no_support`, `is_new_m2m`, `charges_per_addon`) inside `FunctionTransformer`.
   - Handles class imbalance with balanced class/sample weights and tunes the decision threshold on **out-of-fold probabilities** using **F2-score** (prioritizing Recall).
   - Generates global and customer-level **SHAP** explanations plus **Matplotlib** diagnostic plots.

3. **Policy-Grounded RAG Retention Copilot (`src/rag_copilot.py`)**
   - Splits retention policy documents (`data/policies/*.md`) while keeping Policy IDs (`[POL-...]`) intact.
   - Embeds with Hugging Face **`sentence-transformers/all-MiniLM-L6-v2`** and indexes locally with **FAISS**.
   - **Provider-agnostic LLM layer via LangChain `ChatOpenAI`:** supports **OpenAI API (`gpt-4o-mini`)**, **Groq Free Tier (`llama-3.3-70b-versatile`)**, and **Google Gemini Free Tier (`gemini-3-flash-preview`)** via OpenAI-compatible endpoints.
   - **Graceful Fallback:** if no API key is set—or if any cloud API hits rate limits/errors—it automatically degrades to a **deterministic policy-compliant extractive synthesizer** with zero crashes.
   - Enforces inline citations and cumulative offer guardrails (`POL-COMP-01`, `POL-COMP-02`).

4. **Interactive Dashboard & Audit Logging (`app/streamlit_app.py`)**
   - Multi-page **Streamlit + Plotly** app: Executive SQL Analytics, ML Pipeline & SHAP Lab, Live Predictor & AI Copilot, and Prediction Audit Logs.
   - Logs every prediction, threshold, risk tier, SHAP drivers, cited policies, and guidance to `prediction_logs`.

## Quickstart (Windows PowerShell)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Configure PostgreSQL & LLM API Key (OpenAI / Groq / Gemini)
Copy-Item .env.example .env

# 3. Clean data & load normalized 3NF tables
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe -m src.etl_to_db

# 4. Generate EDA charts (Matplotlib)
.\.venv\Scripts\python.exe -m src.analytics

# 5. Train ML pipeline, tune threshold & save SHAP/plots
.\.venv\Scripts\python.exe -m src.train_ml

# 6. Build FAISS policy index
.\.venv\Scripts\python.exe -m src.rag_copilot

# 7. Run verification tests
.\.venv\Scripts\python.exe -m pytest -v

# 8. Launch Streamlit dashboard
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

> **Note:** Leave `DATABASE_URL` blank to use the identical local SQLite fallback, and leave LLM keys blank to run grounded local FAISS extractive mode.

## Project Structure

```text
customer-churn-ai-copilot/
├── app/
│   └── streamlit_app.py              # Interactive Streamlit + Plotly UI (4 pages)
├── artifacts/
│   ├── models/
│   │   ├── metrics_comparison.csv    # 5-fold CV vs held-out test metrics
│   │   ├── model_metadata.json       # Best model, tuned threshold, top SHAP drivers
│   │   └── shap_background.npy       # Background matrix for SHAP LinearExplainer
│   └── plots/
│       ├── eda_cohort_churn.png      # Matplotlib tenure cohort churn + MRR
│       ├── eda_payment_churn.png     # Matplotlib payment method churn
│       ├── model_confusion_matrix.png
│       ├── model_roc_pr_curves.png
│       ├── model_threshold_tuning.png
│       └── shap_global_importance.png
├── data/
│   ├── raw/
│   │   └── telco_customer_churn.csv  # Official IBM Telco CSV (7,043 rows)
│   ├── processed/
│   │   └── telco_cleaned.csv         # Cleaned output from ETL
│   └── policies/                     # 5 grounded retention policy markdown docs
│       ├── compliance_and_guardrails.md
│       ├── contract_upgrade_policy.md
│       ├── payment_and_billing_policy.md
│       ├── pricing_and_discounts.md
│       └── support_and_sla_policy.md
├── sql/
│   ├── 01_schema_postgres.sql        # 3NF PostgreSQL DDL (5 tables + indexes)
│   ├── 02_schema_sqlite.sql          # Identical local SQLite fallback DDL
│   ├── 03_analytics_queries.sql      # JOINs, CTEs, Window Functions, Subqueries
│   └── 04_views_postgres.sql         # vw_customer_360 & vw_cohort_revenue_risk
├── src/
│   ├── __init__.py
│   ├── config.py                     # Env config & provider-agnostic LLM selector
│   ├── db.py                         # SQLAlchemy backend, Decimal->float, audit logs
│   ├── data_loader.py                # Cleaning & stateless feature engineering
│   ├── etl_to_db.py                  # Idempotent normalized 3NF DB loader
│   ├── analytics.py                  # SQL analytics + Matplotlib EDA charts
│   ├── train_ml.py                   # Leak-free CV pipeline + F2 threshold tuning
│   ├── explain.py                    # Customer-level SHAP driver extractor
│   ├── rag_copilot.py                # LangChain + all-MiniLM-L6-v2 + FAISS + LLMs
│   └── predictor.py                  # End-to-end scoring + SHAP + RAG + logging
├── tests/
│   └── test_pipeline.py              # Automated pytest verification suite
├── .env.example                      # Safe env template (no real secrets)
├── .gitignore                        # Excludes .env, .venv, *.db, *.joblib, index
├── requirements.txt
└── README.md
```

## Verified Results (IBM Telco Dataset — 7,043 Rows)

- **Churn Rate:** `26.54%` (`1,869` churned / `7,043` total)
- **Total MRR:** `$456,116.60` | **Churned MRR at Risk:** `$139,130.85`
- **Data Quality:** `11` blank `TotalCharges` values fixed (where `tenure == 0` -> `$0.00`), `0` duplicates

### 5-Fold Stratified CV vs. Held-Out Test Set (20% = 1,409 Rows)

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Precision @0.50 | Recall @0.50 | F1 @0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | **0.8469 ± 0.0104** | 0.6603 | **0.8432** | **0.6539** | 0.5095 | 0.7888 | 0.6191 |
| Logistic Regression | 0.8460 ± 0.0110 | 0.6609 | 0.8416 | 0.6280 | 0.5068 | 0.7914 | 0.6180 |
| Random Forest | 0.8451 ± 0.0083 | 0.6585 | 0.8413 | 0.6498 | 0.5536 | 0.7460 | 0.6355 |

### Out-of-Fold F2 Threshold Tuning (Gradient Boosting)

| Setting | Threshold | Precision | Recall | F1 | F2 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default | `0.50` | `0.5095` | `0.7888` | `0.6191` | `0.7108` | — |
| **Tuned (F2 max)** | **`0.22`** | `0.4027` | **`0.9412`** | `0.5641` | **`0.7426`** | `[[513, 522], [22, 352]]` |

### Top Global Churn Drivers (Mean |SHAP|)

1. `Contract_Month-to-month` (`0.6594`)
2. `tenure` (`0.4074`)
3. `OnlineSecurity_No` (`0.2397`)
4. `InternetService_Fiber optic` (`0.1823`)
5. `PaymentMethod_Electronic check` (`0.1744`)
6. `Contract_Two year` (`0.1666`)
7. `avg_monthly_spend` (`0.1530`) *(engineered feature)*
8. `TechSupport_No` (`0.1404`)

## Diagnostic Visualizations

| Cohort Churn & Revenue Risk | ROC & Precision-Recall Curves |
| :---: | :---: |
| ![Cohort Churn](artifacts/plots/eda_cohort_churn.png) | ![ROC and PR Curves](artifacts/plots/model_roc_pr_curves.png) |

| Out-of-Fold F2 Threshold Tuning | Top 15 Global SHAP Drivers |
| :---: | :---: |
| ![Threshold Tuning](artifacts/plots/model_threshold_tuning.png) | ![Global SHAP](artifacts/plots/shap_global_importance.png) |

## Real-World Engineering Fixes Verified on PostgreSQL 17

| Issue | Root Cause | Resolution |
| :--- | :--- | :--- |
| `TypeError: Decimal * float` | PostgreSQL `ROUND()`/`SUM()` return `decimal.Decimal` | Centralized coercion to `float` in `src/db.py` (`query_df`) |
| `KeyError: 'Contract'` / `'SeniorCitizen'` | PostgreSQL folds unquoted SQL aliases to lowercase | Double-quoted all aliases in `get_customer_360()` + regression test |
| `StringDataRightTruncation` on `rag_mode` | `VARCHAR(30)` too short for `gemini_rag (gemini-3-flash-preview)` | Widened to `VARCHAR(100)` in live DB and `sql/01_schema_postgres.sql` |
| Cloud LLM rate limit / outage risk | External APIs can fail during live demos | `try/except` graceful degradation to local FAISS extractive synthesis |

## Tech Stack

- **Data & SQL:** Python, Pandas, NumPy, PostgreSQL 17 (SQLAlchemy + `psycopg2`), SQLite fallback
- **ML & Explainability:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `StratifiedKFold`), SHAP, Joblib
- **Generative AI / RAG:** LangChain, Hugging Face (`all-MiniLM-L6-v2`), FAISS, Google Gemini 3 Flash / Groq Llama 3.3 / OpenAI API
- **UI, Charts & Testing:** Streamlit, Plotly, Matplotlib, Pytest, Git/GitHub

