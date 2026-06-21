"""
rag_engine.py — Full RAG pipeline orchestrator.

Pipeline:
    Resume text + JD text
        → Extract structured info (Gemini)
        → Build FAISS vector store
        → Retrieve relevant context
        → Analysis prompt → Gemini
        → Structured AnalysisResult

This is the central AI brain of the application.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)
from embedding_service import EmbeddingService
from jd_parser import JDParser, JobDescription
from prompts import (
    ANALYSIS_PROMPT,
    REPORT_SUMMARY_PROMPT,
    RESUME_EXTRACTION_PROMPT,
)
from utils import clean_text, setup_logger, with_retry
from vector_store import VectorStoreManager

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class CandidateInfo:
    """Structured representation of extracted resume data."""
    name: str = "Unknown Candidate"
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    summary: Optional[str] = None

    skills: list[str] = field(default_factory=list)
    technical_skills: list[str] = field(default_factory=list)
    soft_skills: list[str] = field(default_factory=list)
    education: list[dict] = field(default_factory=list)
    experience: list[dict] = field(default_factory=list)
    projects: list[dict] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    total_experience_years: float = 0.0

    def to_context_string(self) -> str:
        parts = [
            f"Candidate: {self.name}",
            f"Total Experience: {self.total_experience_years} years",
            f"Skills: {', '.join(self.skills[:30]) or 'Not listed'}",
            f"Technical Skills: {', '.join(self.technical_skills[:20]) or 'Not listed'}",
        ]
        if self.education:
            edu = self.education[0]
            parts.append(f"Highest Education: {edu.get('degree', '')} in {edu.get('field', '')} from {edu.get('institution', '')}")
        if self.experience:
            exp_titles = [f"{e.get('title', '')} at {e.get('company', '')}" for e in self.experience[:3]]
            parts.append(f"Recent Experience: {'; '.join(exp_titles)}")
        if self.certifications:
            parts.append(f"Certifications: {', '.join(self.certifications[:5])}")
        return "\n".join(parts)


@dataclass
class AnalysisResult:
    """Complete analysis result from the RAG pipeline."""
    candidate_name: str = "Unknown"
    job_title: str = "Unknown Position"

    # Sub-scores (0–100)
    skills_score: int = 0
    experience_score: int = 0
    education_score: int = 0
    project_score: int = 0

    # Skill lists
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    bonus_skills: list[str] = field(default_factory=list)

    # Qualitative analysis
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    skill_analysis: str = ""
    experience_analysis: str = ""
    education_analysis: str = ""
    project_analysis: str = ""
    improvement_suggestions: list[str] = field(default_factory=list)

    # Hiring output
    recommendation: str = ""
    interview_questions: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    positive_signals: list[str] = field(default_factory=list)

    # Executive summary (generated separately)
    executive_summary: str = ""

    # Raw objects for further use
    candidate_info: Optional[CandidateInfo] = None
    job_description: Optional[JobDescription] = None

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-serializable)."""
        from dataclasses import asdict
        d = asdict(self)
        d.pop("candidate_info", None)
        d.pop("job_description", None)
        return d


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

class RAGEngine:
    """
    Orchestrates the full Resume → JD analysis pipeline.

    Usage:
        engine = RAGEngine()
        result = engine.analyze(resume_text, jd_text)
    """

    def __init__(self) -> None:
        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Set it in .env or Streamlit secrets."
            )

        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415

        self._llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_output_tokens=LLM_MAX_TOKENS,
            timeout=LLM_TIMEOUT,
        )
        self._embedding_svc = EmbeddingService()
        self._jd_parser = JDParser(self._llm)
        logger.info("RAGEngine initialized with model: %s", GEMINI_MODEL)

    # ------------------------------------------------------------------
    # Main Public Method
    # ------------------------------------------------------------------

    def analyze(
        self,
        resume_text: str,
        jd_text: str,
        progress_callback: Optional[callable] = None,
    ) -> AnalysisResult:
        """
        Run the full RAG analysis pipeline.

        Args:
            resume_text:        Raw extracted text from the resume.
            jd_text:            Job description text (pasted or extracted).
            progress_callback:  Optional callable(step: int, total: int, msg: str)
                                for streaming progress to the UI.

        Returns:
            AnalysisResult dataclass with all scores and insights.
        """
        def _progress(step: int, total: int, msg: str) -> None:
            if progress_callback:
                progress_callback(step, total, msg)
            logger.info("[%d/%d] %s", step, total, msg)

        total_steps = 6

        # Step 1: Clean & validate inputs
        _progress(1, total_steps, "Cleaning and preparing documents…")
        resume_text = clean_text(resume_text)
        jd_text = clean_text(jd_text)

        if len(resume_text) < 50:
            raise ValueError("Resume text is too short to analyze.")
        if len(jd_text) < 30:
            raise ValueError("Job description text is too short to analyze.")

        # Step 2: Build FAISS vector store from combined text
        _progress(2, total_steps, "Building semantic search index…")
        combined_text = f"RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{jd_text}"
        vs_manager = VectorStoreManager(self._embedding_svc)
        vs_manager.create_store(combined_text, metadata={"session": "analysis"})

        # Step 3: Extract structured resume info
        _progress(3, total_steps, "Extracting candidate information from resume…")
        candidate_info = self._extract_resume_info(resume_text)

        # Step 4: Extract structured JD info
        _progress(4, total_steps, "Parsing job description requirements…")
        jd = self._jd_parser.parse(jd_text)

        # Step 5: Retrieve context + run analysis
        _progress(5, total_steps, "Running AI matching analysis…")
        context_docs = vs_manager.similarity_search(
            f"skills experience {jd.job_title} requirements",
            k=5,
        )
        context = "\n\n".join(doc.page_content for doc in context_docs)
        result = self._run_analysis(candidate_info, jd, context)

        # Step 6: Generate executive summary
        _progress(6, total_steps, "Generating executive summary…")
        from scoring_engine import ScoringEngine  # noqa: PLC0415
        se = ScoringEngine()
        overall_score = se.calculate_weighted_score(result)
        from utils import get_hiring_decision  # noqa: PLC0415
        decision = get_hiring_decision(overall_score)
        result.executive_summary = self._generate_summary(result, overall_score, decision)
        result.candidate_info = candidate_info
        result.job_description = jd

        logger.info(
            "Analysis complete: %s → %s | Score: %.1f",
            candidate_info.name,
            jd.job_title,
            overall_score,
        )
        return result

    # ------------------------------------------------------------------
    # Private Methods
    # ------------------------------------------------------------------

    @with_retry(max_attempts=2, delay=3.0)
    def _extract_resume_info(self, resume_text: str) -> CandidateInfo:
        """Call LLM to extract structured candidate info from resume text."""
        chain = RESUME_EXTRACTION_PROMPT | self._llm
        response = chain.invoke({"resume_text": resume_text[:8000]})  # token safety
        raw = self._clean_json(response.content if hasattr(response, "content") else str(response))

        try:
            data = json.loads(raw)
            return CandidateInfo(**{
                k: v for k, v in data.items()
                if k in CandidateInfo.__dataclass_fields__
            })
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Resume extraction JSON error: %s. Using minimal info.", exc)
            from utils import extract_email, extract_phone  # noqa: PLC0415
            return CandidateInfo(
                email=extract_email(resume_text),
                phone=extract_phone(resume_text),
            )

    @with_retry(max_attempts=2, delay=3.0)
    def _run_analysis(
        self,
        candidate: CandidateInfo,
        jd: JobDescription,
        context: str,
    ) -> AnalysisResult:
        """Run the main matching analysis chain."""
        chain = ANALYSIS_PROMPT | self._llm
        response = chain.invoke({
            "resume_info": candidate.to_context_string(),
            "jd_info": jd.to_context_string(),
            "context": context[:3000],  # token safety
        })

        raw = self._clean_json(response.content if hasattr(response, "content") else str(response))

        try:
            data = json.loads(raw)
            return AnalysisResult(**{
                k: v for k, v in data.items()
                if k in AnalysisResult.__dataclass_fields__
            })
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("Analysis JSON parse error: %s\nRaw: %s", exc, raw[:500])
            # Return a default result so UI doesn't crash
            return AnalysisResult(
                candidate_name=candidate.name,
                job_title=jd.job_title,
                skills_score=50,
                experience_score=50,
                education_score=50,
                project_score=50,
                recommendation="Analysis could not be fully parsed. Please retry.",
            )

    def _generate_summary(
        self,
        result: AnalysisResult,
        overall_score: float,
        decision: str,
    ) -> str:
        """Generate a short executive summary paragraph."""
        try:
            chain = REPORT_SUMMARY_PROMPT | self._llm
            response = chain.invoke({
                "candidate_name": result.candidate_name,
                "job_title": result.job_title,
                "overall_score": f"{overall_score:.0f}",
                "hiring_decision": decision,
                "strengths": ", ".join(result.strengths[:3]),
                "weaknesses": ", ".join(result.weaknesses[:2]),
                "recommendation": result.recommendation[:300],
            })
            return response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            logger.warning("Summary generation failed: %s", exc)
            return result.recommendation

    @staticmethod
    def _clean_json(text: str) -> str:
        """Strip markdown code fences from LLM output."""
        import re
        text = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.MULTILINE)
        text = re.sub(r"\n?```\s*$", "", text.strip(), flags=re.MULTILINE)
        return text.strip()
