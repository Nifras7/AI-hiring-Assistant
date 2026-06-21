"""
utils.py — Shared utility functions for the AI Resume Screening System.

Provides:
  - Logging setup (structured, color-coded)
  - File validation helpers
  - Text cleaning utilities
  - Streamlit session-state helpers
  - Retry decorator
"""
from __future__ import annotations

import logging
import re
import unicodedata
from functools import wraps
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create a named logger with a clean format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# File Validation
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS: set[str] = {"pdf", "docx"}


def validate_file(file_obj: Any, max_size_bytes: int) -> tuple[bool, str]:
    """
    Validate an uploaded Streamlit file object.

    Returns:
        (is_valid: bool, error_message: str)
    """
    if file_obj is None:
        return False, "No file provided."

    name: str = getattr(file_obj, "name", "")
    ext = Path(name).suffix.lstrip(".").lower()

    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '.{ext}'. Allowed: {ALLOWED_EXTENSIONS}"

    size = getattr(file_obj, "size", 0)
    if size > max_size_bytes:
        mb = max_size_bytes / (1024 * 1024)
        return False, f"File exceeds {mb:.0f} MB limit."

    return True, ""


def get_file_extension(filename: str) -> str:
    """Return lowercase file extension without leading dot."""
    return Path(filename).suffix.lstrip(".").lower()


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalize and clean extracted document text.

    - Normalize unicode (NFKC)
    - Remove control characters
    - Collapse excessive whitespace
    - Strip leading/trailing whitespace
    """
    if not text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Remove control chars except newline and tab
    text = re.sub(r"[^\S\n\t]+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)

    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def truncate_text(text: str, max_chars: int = 4000) -> str:
    """Truncate text to max_chars, appending ellipsis if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


def extract_email(text: str) -> str | None:
    """Extract the first email address found in text."""
    pattern = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    match = re.search(pattern, text)
    return match.group(0) if match else None


def extract_phone(text: str) -> str | None:
    """Extract the first phone number found in text."""
    pattern = r"[\+]?[(]?[0-9]{1,4}[)]?[-\s\.]?[(]?[0-9]{1,4}[)]?[-\s\.]?[0-9]{3,4}[-\s\.]?[0-9]{3,4}"
    match = re.search(pattern, text)
    return match.group(0).strip() if match else None


# ---------------------------------------------------------------------------
# Streamlit Session State Helpers
# ---------------------------------------------------------------------------

def init_session_state(defaults: dict[str, Any]) -> None:
    """
    Initialize Streamlit session state keys with default values
    if they are not already set.
    """
    try:
        import streamlit as st  # noqa: PLC0415
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
    except ImportError:
        logger.warning("Streamlit not available; session state init skipped.")


def get_state(key: str, default: Any = None) -> Any:
    """Safe getter for Streamlit session state."""
    try:
        import streamlit as st  # noqa: PLC0415
        return st.session_state.get(key, default)
    except ImportError:
        return default


def set_state(key: str, value: Any) -> None:
    """Safe setter for Streamlit session state."""
    try:
        import streamlit as st  # noqa: PLC0415
        st.session_state[key] = value
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Retry Decorator
# ---------------------------------------------------------------------------

def with_retry(max_attempts: int = 3, delay: float = 2.0) -> Callable:
    """
    Decorator that retries a function on exception with exponential backoff.
    Useful for API calls that may transiently fail.
    """
    import time

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    wait = delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Attempt %d/%d failed for %s: %s. Retrying in %.1fs…",
                        attempt, max_attempts, func.__name__, exc, wait,
                    )
                    time.sleep(wait)
            raise RuntimeError(
                f"{func.__name__} failed after {max_attempts} attempts"
            ) from last_exc
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Score Helpers
# ---------------------------------------------------------------------------

def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Clamp a float value to [lo, hi]."""
    return max(lo, min(hi, value))


def get_score_color(score: float) -> str:
    """Return a hex color string based on score (red → yellow → green)."""
    if score >= 80:
        return "#22c55e"  # green
    if score >= 65:
        return "#84cc16"  # lime
    if score >= 50:
        return "#eab308"  # yellow
    if score >= 35:
        return "#f97316"  # orange
    return "#ef4444"      # red


def get_hiring_decision(score: float) -> str:
    """Map a numeric score to a hiring decision label."""
    from config import SCORE_THRESHOLDS  # noqa: PLC0415
    for label, threshold in SCORE_THRESHOLDS.items():
        if score >= threshold:
            return label
    return "Not a Match"
