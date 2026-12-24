"""Central configuration for paths, database, ML, and RAG settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_customer_churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "processed" / "telco_cleaned.csv"
POLICIES_DIR = DATA_DIR / "policies"

SQL_DIR = PROJECT_ROOT / "sql"
SCHEMA_POSTGRES_PATH = SQL_DIR / "01_schema_postgres.sql"
SCHEMA_SQLITE_PATH = SQL_DIR / "02_schema_sqlite.sql"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
FAISS_INDEX_DIR = ARTIFACTS_DIR / "faiss_index"

MODEL_PIPELINE_PATH = MODELS_DIR / "best_model_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_PATH = MODELS_DIR / "metrics_comparison.csv"
SQLITE_DB_PATH = ARTIFACTS_DIR / "churn_copilot.db"

# Dataset source
IBM_TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# Runtime environment settings
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()

# Reproducibility
RANDOM_STATE = 42

# Ensure runtime folders exist
for _dir in (
    DATA_DIR / "raw",
    DATA_DIR / "processed",
    MODELS_DIR,
    PLOTS_DIR,
    FAISS_INDEX_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)
