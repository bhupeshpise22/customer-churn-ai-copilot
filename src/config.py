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

def _get_setting(key: str, default: str = "") -> str:
    """Read setting from environment/.env first, then Streamlit Cloud secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


# Runtime environment settings
DATABASE_URL = _get_setting("DATABASE_URL")

# LLM Providers (OpenAI-compatible via LangChain ChatOpenAI)
# Priority order: OpenAI -> Groq (free tier) -> Gemini (free tier) -> Local FAISS Extractive
OPENAI_API_KEY = _get_setting("OPENAI_API_KEY")
OPENAI_MODEL = _get_setting("OPENAI_MODEL", "gpt-4o-mini")

GROQ_API_KEY = _get_setting("GROQ_API_KEY")
GROQ_MODEL = _get_setting("GROQ_MODEL", "llama-3.3-70b-versatile")

GEMINI_API_KEY = _get_setting("GEMINI_API_KEY")
GEMINI_MODEL = _get_setting("GEMINI_MODEL", "gemini-3-flash-preview")

EMBEDDING_MODEL = _get_setting(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


def get_active_rag_provider() -> dict[str, str]:
    """Return active LLM provider settings based on configured env keys."""
    if OPENAI_API_KEY:
        return {
            "provider": "openai",
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "base_url": "",
            "label": f"OpenAI API ({OPENAI_MODEL})",
        }
    if GROQ_API_KEY:
        return {
            "provider": "groq",
            "model": GROQ_MODEL,
            "api_key": GROQ_API_KEY,
            "base_url": "https://api.groq.com/openai/v1",
            "label": f"Groq Free Tier ({GROQ_MODEL})",
        }
    if GEMINI_API_KEY:
        return {
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "api_key": GEMINI_API_KEY,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "label": f"Google Gemini Free Tier ({GEMINI_MODEL})",
        }
    return {
        "provider": "local",
        "model": "extractive-faiss",
        "api_key": "",
        "base_url": "",
        "label": "Local FAISS Extractive RAG",
    }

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
