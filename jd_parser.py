"""
jd_parser.py — Job Description parser using LangChain + Gemini.

Extracts structured fields (required skills, experience, education, etc.)
from free-text job descriptions using a structured output chain.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from pydantic import BaseModel, Field

from utils import clean_json_response, with_retry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class JobDescription(BaseModel):
    """Structured representation of a parsed Job Description."""

    job_title: str = Field(default="Unknown Position")
    company: Optional[str] = Field(default=None)
    location: Optional[str] = Field(default=None)
    employment_type: Optional[str] = Field(default=None)

    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)

    required_experience_years: Optional[float] = Field(default=None)
    experience_description: Optional[str] = Field(default=None)
    required_education: Optional[str] = Field(default=None)

    responsibilities: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    @property
    def all_required(self) -> list[str]:
        """Combined list of all required skills and keywords."""
        return list(dict.fromkeys(self.required_skills + self.keywords))

    def to_context_string(self) -> str:
        """
        Serialize to a readable string for use as LLM context.
        Keeps it compact so it fits well in prompts.
        """
        parts = [
            f"Job Title: {self.job_title}",
            f"Company: {self.company or 'Not specified'}",
            f"Required Experience: {self.required_experience_years or 'Not specified'} years",
            f"Education: {self.required_education or 'Not specified'}",
            f"Required Skills: {', '.join(self.required_skills) or 'Not specified'}",
            f"Preferred Skills: {', '.join(self.preferred_skills) or 'None'}",
            f"Key Responsibilities: {'; '.join(self.responsibilities[:5]) or 'Not specified'}",
            f"Keywords: {', '.join(self.keywords) or 'None'}",
        ]
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# JD Parser Class
# ---------------------------------------------------------------------------

class JDParser:
    """
    Parses a job description text into a structured JobDescription object
    using a LangChain chain with Gemini as the LLM.

    Usage:
        parser = JDParser(llm)
        jd = parser.parse("We are looking for a senior Python developer…")
    """

    def __init__(self, llm: object) -> None:
        """
        Args:
            llm: An instantiated LangChain LLM (e.g., ChatGoogleGenerativeAI).
        """
        self.llm = llm
        self._chain = self._build_chain()

    def _build_chain(self) -> object:
        """Build the LangChain extraction chain."""
        from prompts import JD_EXTRACTION_PROMPT  # noqa: PLC0415
        return JD_EXTRACTION_PROMPT | self.llm

    def parse(self, jd_text: str) -> JobDescription:
        """
        Extract structured information from a job description.

        Args:
            jd_text: Raw job description text.

        Returns:
            JobDescription Pydantic model.

        Raises:
            ValueError: If jd_text is empty.
            RuntimeError: If LLM call fails after retries.
        """
        if not jd_text or not jd_text.strip():
            raise ValueError("Job description text cannot be empty.")

        logger.info("Parsing job description (%d chars)…", len(jd_text))

        raw = ""
        try:
            response = self._invoke_chain(jd_text)
            raw = self._strip_code_fences(response)
            if not raw:
                raise json.JSONDecodeError("Empty LLM response", "", 0)
            data = json.loads(raw)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                data = data[0]
            if not isinstance(data, dict):
                raise TypeError(f"Expected JSON object, got {type(data).__name__}")
            jd = JobDescription(**self._sanitize_jd_data(data))
            logger.info("JD parsed successfully: %s", jd.job_title)
            return jd

        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.error("JD parser: JSON/validation error: %s\nRaw: %s", exc, raw[:300])
            # Return a minimal JD to allow the workflow to continue
            return self._fallback_parse(jd_text)

        except Exception as exc:
            logger.error("JD parser failed: %s", exc)
            raise RuntimeError(f"Failed to parse job description: {exc}") from exc

    @with_retry(max_attempts=2, delay=2.0)
    def _invoke_chain(self, jd_text: str) -> object:
        """Invoke the JD extraction chain with retry on transient errors."""
        return self._chain.invoke({"jd_text": jd_text[:12000]})

    @staticmethod
    def _sanitize_jd_data(data: dict) -> dict:
        """Sanitize LLM-extracted JD dict so None/invalid types match JobDescription."""
        list_fields = {
            "required_skills",
            "preferred_skills",
            "responsibilities",
            "nice_to_have",
            "keywords",
        }
        opt_str_fields = {
            "company",
            "location",
            "employment_type",
            "experience_description",
            "required_education",
        }
        out: dict = {}
        for k, v in data.items():
            if k not in JobDescription.model_fields:
                continue
            if k == "job_title":
                out[k] = str(v).strip() if v else "Unknown Position"
            elif k in list_fields:
                out[k] = [str(item) for item in v if item is not None] if isinstance(v, list) else []
            elif k in opt_str_fields:
                out[k] = str(v).strip() if v is not None else None
            elif k == "required_experience_years":
                try:
                    out[k] = max(0.0, float(v)) if v is not None else None
                except (TypeError, ValueError):
                    out[k] = None
        return out

    def _fallback_parse(self, jd_text: str) -> JobDescription:
        """
        Simple regex-based fallback when LLM parsing fails.
        Extracts at least some skills via keyword matching.
        """
        import re

        common_skills = [
            "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "Go", "Rust",
            "React", "Angular", "Vue", "Node.js", "Django", "FastAPI", "Flask",
            "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
            "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis",
            "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
            "LangChain", "OpenAI", "Gemini", "NLP",
            "Git", "CI/CD", "Agile", "REST", "GraphQL",
        ]

        found_skills = [
            skill for skill in common_skills
            if re.search(rf"\b{re.escape(skill)}\b", jd_text, re.IGNORECASE)
        ]

        exp_match = re.search(r"(\d+)\+?\s*years?", jd_text, re.IGNORECASE)
        exp_years = float(exp_match.group(1)) if exp_match else None

        return JobDescription(
            job_title="Position (parsed via fallback)",
            required_skills=found_skills,
            required_experience_years=exp_years,
        )

    @staticmethod
    def _strip_code_fences(text: object) -> str:
        """Normalize LLM response and remove markdown code fences if present."""
        return clean_json_response(text)
