"""
config.py — Centralized configuration for the AI Resume Screening System.

All application-level constants, model names, scoring weights, and path
settings are defined here. Import from this module instead of scattering
magic strings throughout the codebase.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

load_dotenv()  # loads .env in development; Streamlit Cloud uses secrets.toml


def _get_secret(key: str, default: str = "") -> str:
    """Read from Streamlit secrets first, then env vars, then default."""
    try:
        import streamlit as st  # noqa: PLC0415
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


# ---------------------------------------------------------------------------
# API Keys & Model Names
# ---------------------------------------------------------------------------

GOOGLE_API_KEY: str = _get_secret("GOOGLE_API_KEY")
GEMINI_MODEL: str = _get_secret("GEMINI_MODEL", "gemini-2.5-pro")
EMBEDDING_MODEL: str = _get_secret("EMBEDDING_MODEL", "models/gemini-embedding-2")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR: Path = Path(__file__).parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
VECTOR_DB_DIR: Path = DATA_DIR / "vector_db"
REPORTS_DIR: Path = DATA_DIR / "reports"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Ensure directories exist at import time
for _dir in (UPLOADS_DIR, VECTOR_DB_DIR, REPORTS_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Document Processing
# ---------------------------------------------------------------------------

SUPPORTED_RESUME_TYPES: list[str] = ["pdf", "docx"]
MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "10"))
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024

# Text splitter settings
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200

# FAISS retriever
RETRIEVER_K: int = 5  # number of chunks to retrieve

# ---------------------------------------------------------------------------
# Scoring Weights (must sum to 1.0)
# ---------------------------------------------------------------------------

SCORE_WEIGHTS: dict[str, float] = {
    "skills": 0.40,
    "experience": 0.30,
    "projects": 0.20,
    "education": 0.10,
}

assert abs(sum(SCORE_WEIGHTS.values()) - 1.0) < 1e-9, "Score weights must sum to 1.0"

# Score thresholds for hiring decision labels
SCORE_THRESHOLDS: dict[str, int] = {
    "Strong Match": 80,
    "Good Match": 65,
    "Partial Match": 50,
    "Weak Match": 35,
    "Not a Match": 0,
}

# ---------------------------------------------------------------------------
# LLM Settings
# ---------------------------------------------------------------------------

LLM_TEMPERATURE: float = 0.1       # Low temp for deterministic structured output
LLM_MAX_TOKENS: int = 8192
LLM_TIMEOUT: int = 120             # seconds

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------

APP_NAME: str = "AI Hiring Assistant"
APP_SUBTITLE: str = "Resume Screening & Job Matching System"
APP_VERSION: str = "1.0.0"
APP_ICON: str = "🤖"
