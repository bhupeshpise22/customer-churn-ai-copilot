"""Database layer supporting PostgreSQL (primary) and SQLite (fallback).

When DATABASE_URL is set (e.g. local PostgreSQL, Neon, Supabase), SQLAlchemy
connects to PostgreSQL using psycopg2. When left blank, it uses a local SQLite
database with the exact same normalized 3NF schema so the app runs out of the box.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import (
    DATABASE_URL,
    SCHEMA_POSTGRES_PATH,
    SCHEMA_SQLITE_PATH,
    SQLITE_DB_PATH,
)

_ENGINE: Engine | None = None


def get_database_url() -> str:
    """Return configured PostgreSQL URL or local SQLite fallback URL."""
    if DATABASE_URL:
        return DATABASE_URL
    return f"sqlite:///{SQLITE_DB_PATH.as_posix()}"


def get_dialect() -> str:
    """Return active SQL dialect name ('postgresql' or 'sqlite')."""
    url = get_database_url()
    if url.startswith("postgresql"):
        return "postgresql"
    return "sqlite"


def get_engine() -> Engine:
    """Create (and cache) the SQLAlchemy Engine."""
    global _ENGINE
    if _ENGINE is None:
        url = get_database_url()
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _ENGINE = create_engine(url, future=True, pool_pre_ping=True, connect_args=connect_args)
    return _ENGINE


def _split_sql_statements(sql_script: str) -> list[str]:
    """Split a .sql file into individual executable statements."""
    cleaned_lines = []
    for line in sql_script.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        cleaned_lines.append(line)
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def init_schema(engine: Engine | None = None) -> str:
    """Create normalized 3NF tables and indexes using dialect-matched DDL."""
    eng = engine or get_engine()
    dialect = eng.dialect.name
    schema_path = SCHEMA_POSTGRES_PATH if dialect == "postgresql" else SCHEMA_SQLITE_PATH
    sql_script = schema_path.read_text(encoding="utf-8")

    with eng.begin() as conn:
        for stmt in _split_sql_statements(sql_script):
            conn.execute(text(stmt))
    return dialect


def query_df(sql: str, params: dict[str, Any] | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """Execute a SELECT query and return the result as a pandas DataFrame.

    Converts PostgreSQL ``decimal.Decimal`` columns to float so downstream
    Pandas, Matplotlib, and Plotly operations behave identically to SQLite.
    """
    eng = engine or get_engine()
    with eng.connect() as conn:
        result = conn.execute(text(sql), params or {})
        df = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
    for col in df.columns:
        if df[col].dtype == "object" and df[col].map(lambda v: isinstance(v, Decimal)).any():
            df[col] = df[col].map(lambda v: float(v) if isinstance(v, Decimal) else v)
    return df


def log_prediction(
    *,
    customer_id: str | None,
    model_name: str,
    churn_probability: float,
    threshold_used: float,
    predicted_churn: bool,
    risk_tier: str,
    monthly_revenue_risk: float,
    top_shap_drivers: list[dict[str, Any]],
    rag_mode: str,
    cited_policies: list[str],
    recommendation_text: str,
    input_snapshot: dict[str, Any],
    engine: Engine | None = None,
) -> None:
    """Persist an inference + RAG recommendation audit record to prediction_logs."""
    eng = engine or get_engine()
    init_schema(eng)

    is_pg = eng.dialect.name == "postgresql"
    pred_val: Any = bool(predicted_churn) if is_pg else int(bool(predicted_churn))

    insert_sql = text(
        """
        INSERT INTO prediction_logs (
            customer_id,
            model_name,
            churn_probability,
            threshold_used,
            predicted_churn,
            risk_tier,
            monthly_revenue_risk,
            top_shap_drivers,
            rag_mode,
            cited_policies,
            recommendation_text,
            input_snapshot_json
        ) VALUES (
            :customer_id,
            :model_name,
            :churn_probability,
            :threshold_used,
            :predicted_churn,
            :risk_tier,
            :monthly_revenue_risk,
            :top_shap_drivers,
            :rag_mode,
            :cited_policies,
            :recommendation_text,
            :input_snapshot_json
        )
        """
    )

    with eng.begin() as conn:
        conn.execute(
            insert_sql,
            {
                "customer_id": customer_id or "CUSTOM-INPUT",
                "model_name": model_name,
                "churn_probability": round(float(churn_probability), 4),
                "threshold_used": round(float(threshold_used), 3),
                "predicted_churn": pred_val,
                "risk_tier": risk_tier,
                "monthly_revenue_risk": round(float(monthly_revenue_risk), 2),
                "top_shap_drivers": json.dumps(top_shap_drivers),
                "rag_mode": rag_mode,
                "cited_policies": ", ".join(cited_policies),
                "recommendation_text": recommendation_text,
                "input_snapshot_json": json.dumps(input_snapshot),
            },
        )


def fetch_recent_logs(limit: int = 50, engine: Engine | None = None) -> pd.DataFrame:
    """Return recent prediction audit logs from prediction_logs."""
    eng = engine or get_engine()
    init_schema(eng)
    sql = """
        SELECT
            log_id,
            created_at,
            customer_id,
            model_name,
            churn_probability,
            threshold_used,
            predicted_churn,
            risk_tier,
            monthly_revenue_risk,
            rag_mode,
            cited_policies,
            top_shap_drivers,
            recommendation_text
        FROM prediction_logs
        ORDER BY log_id DESC
        LIMIT :limit
    """
    return query_df(sql, {"limit": limit}, engine=eng)
