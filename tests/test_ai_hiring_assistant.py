"""
Comprehensive unit and integration tests for AI Hiring Assistant.
External Gemini API calls are mocked in unit tests.
"""
from __future__ import annotations

import io
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jd_parser import JDParser, JobDescription
from rag_engine import AnalysisResult, CandidateInfo, RAGEngine
from report_generator import ReportGenerator
from resume_parser import ResumeParser
from scoring_engine import ScoringEngine
from utils import (
    clean_json_response,
    ensure_session_state,
    get_hiring_decision,
    normalize_llm_response,
    sanitize_filename_slug,
    validate_file,
    with_retry,
)
from vector_store import VectorStoreManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_llm_mock(response_content):
    """Create a mock Runnable-compatible LLM returning AIMessage-like object."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    return RunnableLambda(lambda _inp: AIMessage(content=response_content))


def _make_engine_with_mock(llm_mock) -> RAGEngine:
    """Construct a RAGEngine without hitting real Gemini APIs."""
    engine = RAGEngine.__new__(RAGEngine)
    engine._llm = llm_mock
    engine._embedding_svc = MagicMock()
    engine._jd_parser = JDParser(llm_mock)
    return engine


# ---------------------------------------------------------------------------
# 1–6: LLM Response Normalization & JSON Extraction
# ---------------------------------------------------------------------------

class TestLLMResponseNormalization:
    def test_json_string_response(self):
        payload = '{"name": "Alice", "skills": ["Python"]}'
        assert clean_json_response(payload) == payload
        assert json.loads(clean_json_response(payload))["name"] == "Alice"

    def test_markdown_wrapped_json_response(self):
        wrapped = 'Here is the result:\n```json\n{"name": "Bob", "skills_score": 88}\n```\nDone.'
        cleaned = clean_json_response(wrapped)
        assert json.loads(cleaned) == {"name": "Bob", "skills_score": 88}

    def test_list_based_gemini_text_response(self):
        content = [
            {"type": "thinking", "thinking": "internal reasoning"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "text", "text": '```json\n{"name": "Carol", "skills": ["SQL"]}\n```'},
        ]
        cleaned = clean_json_response(content)
        data = json.loads(cleaned)
        assert data["name"] == "Carol"
        assert data["skills"] == ["SQL"]

    def test_multiple_text_blocks(self):
        content = [
            {"type": "text", "text": '{"name": "Dave",'},
            {"type": "text", "text": '"skills": ["Go", "Docker"]}'},
        ]
        normalized = normalize_llm_response(content)
        data = json.loads(clean_json_response(normalized))
        assert data["name"] == "Dave"
        assert data["skills"] == ["Go", "Docker"]

    def test_empty_llm_response(self):
        assert normalize_llm_response(None) == ""
        assert normalize_llm_response("") == ""
        assert normalize_llm_response([]) == ""
        assert normalize_llm_response([{"type": "thinking", "thinking": "only thinking"}]) == ""
        assert clean_json_response([]) == ""

    def test_invalid_json_response_fallback_resume_and_jd(self):
        bad_llm = _make_llm_mock("Not valid JSON at all {{{")
        engine = _make_engine_with_mock(bad_llm)

        info = engine._extract_resume_info("Contact alice@example.com or +1-555-123-4567 for Python role.")
        assert isinstance(info, CandidateInfo)
        assert info.email == "alice@example.com"
        assert info.phone is not None

        jd = engine._jd_parser.parse("Looking for Python and Docker engineer with 3+ years experience.")
        assert isinstance(jd, JobDescription)
        assert "Python" in jd.required_skills
        assert jd.required_experience_years == 3.0

        analysis = engine._run_analysis(info, jd, "some context")
        assert isinstance(analysis, AnalysisResult)
        assert analysis.skills_score == 50
        assert "retry" in analysis.recommendation.lower()


# ---------------------------------------------------------------------------
# 7–8: Missing / Null Fields in Resume & JD
# ---------------------------------------------------------------------------

class TestMissingFieldsSanitization:
    def test_missing_and_null_resume_fields(self):
        llm_mock = _make_llm_mock([
            {
                "type": "text",
                "text": json.dumps({
                    "name": None,
                    "email": None,
                    "skills": None,
                    "technical_skills": ["Python", None],
                    "education": None,
                    "experience": [{"title": "Dev", "company": "Acme"}],
                    "projects": None,
                    "certifications": None,
                    "total_experience_years": None,
                }),
            }
        ])
        engine = _make_engine_with_mock(llm_mock)
        info = engine._extract_resume_info("Resume text with enough characters for extraction.")
        assert info.name == "Unknown Candidate"
        assert info.skills == []
        assert info.technical_skills == ["Python"]
        assert info.education == []
        assert info.total_experience_years == 0.0
        ctx = info.to_context_string()
        assert "Unknown Candidate" in ctx
        assert "Dev at Acme" in ctx

    def test_missing_and_null_jd_fields(self):
        llm_mock = _make_llm_mock([
            {
                "type": "text",
                "text": json.dumps({
                    "job_title": None,
                    "required_skills": None,
                    "preferred_skills": ["AWS"],
                    "required_experience_years": "invalid",
                    "keywords": ["Python", "AWS"],
                }),
            }
        ])
        parser = JDParser(llm_mock)
        jd = parser.parse("We need an engineer.")
        assert jd.job_title == "Unknown Position"
        assert jd.required_skills == []
        assert jd.preferred_skills == ["AWS"]
        assert jd.required_experience_years is None
        assert jd.all_required == ["Python", "AWS"]


# ---------------------------------------------------------------------------
# 9–10: Uploaded File Validation & Resume Parsing
# ---------------------------------------------------------------------------

class TestFileValidationAndParsing:
    def test_invalid_uploaded_files(self):
        bad_ext = SimpleNamespace(name="malware.exe", size=1024)
        ok, msg = validate_file(bad_ext, 10 * 1024 * 1024)
        assert not ok
        assert "Unsupported" in msg

        too_big = SimpleNamespace(name="huge.pdf", size=20 * 1024 * 1024)
        ok, msg = validate_file(too_big, 10 * 1024 * 1024)
        assert not ok
        assert "exceeds" in msg

        parser = ResumeParser()
        with pytest.raises(ValueError, match="Unsupported file type"):
            parser.extract_text(b"abc", "resume.exe")

        with pytest.raises(RuntimeError):
            parser.extract_text(b"not a real pdf", "corrupt.pdf")

    def test_empty_uploaded_files(self):
        empty_file = SimpleNamespace(name="empty.pdf", size=0)
        ok, msg = validate_file(empty_file, 10 * 1024 * 1024)
        assert not ok
        assert "empty" in msg.lower()

        parser = ResumeParser()
        with pytest.raises(ValueError, match="empty"):
            parser.extract_text(b"", "empty.pdf")

        with pytest.raises(RuntimeError, match="empty"):
            parser.extract_text(b"   \n  ", "empty.txt")

    def test_valid_txt_and_docx_parsing(self):
        from docx import Document

        parser = ResumeParser()
        txt = parser.extract_text(b"Alice Smith\nSenior Python Developer\n5 years experience", "resume.txt")
        assert "Alice Smith" in txt

        doc = Document()
        doc.add_paragraph("Bob Jones")
        doc.add_paragraph("Backend Engineer with FastAPI and PostgreSQL")
        buf = io.BytesIO()
        doc.save(buf)
        docx_text = parser.extract_text(buf.getvalue(), "resume.docx")
        assert "Bob Jones" in docx_text
        assert "FastAPI" in docx_text


# ---------------------------------------------------------------------------
# 11–12: Scoring Engine
# ---------------------------------------------------------------------------

class TestScoringEngine:
    def test_scoring_boundaries(self):
        engine = ScoringEngine()
        high = AnalysisResult(skills_score=150, experience_score=120, project_score=100, education_score=100)
        ms_high = engine.score(high)
        assert ms_high.overall_score == 100.0
        assert ms_high.skills_score == 100.0
        assert ms_high.grade == "A+"
        assert ms_high.hiring_decision == "Strong Match"

        low = AnalysisResult(skills_score=-10, experience_score=None, project_score="bad", education_score=0)
        ms_low = engine.score(low)
        assert ms_low.overall_score == 0.0
        assert ms_low.grade == "F"
        assert ms_low.hiring_decision == "Not a Match"
        assert get_hiring_decision(65.0) == "Good Match"

    def test_weighted_score_calculation(self):
        engine = ScoringEngine()
        res = AnalysisResult(
            skills_score=80,      # 80 * 0.40 = 32
            experience_score=70,  # 70 * 0.30 = 21
            project_score=60,     # 60 * 0.20 = 12
            education_score=50,   # 50 * 0.10 = 5
        )
        ms = engine.score(res)
        assert ms.overall_score == 70.0
        assert ms.grade == "B"
        assert ms.breakdown["skills_contribution"] == pytest.approx(32.0)
        assert ms.breakdown["experience_contribution"] == pytest.approx(21.0)
        assert ms.breakdown["project_contribution"] == pytest.approx(12.0)
        assert ms.breakdown["education_contribution"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 13: FAISS VectorStoreManager Empty-Input & Path Safety
# ---------------------------------------------------------------------------

class TestVectorStoreManager:
    def test_faiss_empty_input_handling_and_path_safety(self):
        mock_emb_svc = MagicMock()
        mock_emb_svc.langchain_embeddings = MagicMock()
        mgr = VectorStoreManager(mock_emb_svc)

        with pytest.raises(ValueError, match="No documents to index"):
            mgr.create_store("   \n  ")

        with pytest.raises(ValueError, match="Document list is empty"):
            mgr.create_store_from_documents([])

        # add_texts with empty strings should skip cleanly without crashing
        mgr.add_texts(["", "   "])
        assert not mgr.is_ready

        # similarity_search on empty query returns [] when store is initialized
        mgr._store = MagicMock()
        assert mgr.similarity_search("   ") == []
        assert mgr.similarity_search("python", k=0) == []

        # Path traversal sanitization stays inside VECTOR_DB_DIR
        resolved = mgr._resolve_store_path("../../etc/passwd")
        assert resolved.parent.name == "vector_db"


# ---------------------------------------------------------------------------
# 14–15: Gemini API Failure & Retry Behavior
# ---------------------------------------------------------------------------

class TestRetryAndAPIFailures:
    def test_retry_transient_then_succeed(self):
        calls = {"count": 0}

        @with_retry(max_attempts=3, delay=0.01)
        def flaky():
            calls["count"] += 1
            if calls["count"] < 2:
                raise ConnectionError("429 ResourceExhausted")
            return "ok"

        assert flaky() == "ok"
        assert calls["count"] == 2

    def test_no_retry_on_permanent_error(self):
        calls = {"count": 0}

        @with_retry(max_attempts=3, delay=0.01)
        def bad_config():
            calls["count"] += 1
            raise ValueError("API key not valid")

        with pytest.raises(ValueError, match="API key not valid"):
            bad_config()
        assert calls["count"] == 1

    def test_gemini_api_failure_propagates_after_retries(self):
        def _fail(_inp):
            raise TimeoutError("Gemini API timed out")

        from langchain_core.runnables import RunnableLambda

        failing_llm = RunnableLambda(_fail)
        engine = _make_engine_with_mock(failing_llm)
        with patch("time.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="_extract_resume_info failed after 2 attempts"):
                engine._extract_resume_info("Valid resume text " * 10)


# ---------------------------------------------------------------------------
# 16: Streamlit Session State & Slug Sanitization
# ---------------------------------------------------------------------------

class TestSessionStateAndSanitization:
    def test_streamlit_session_state_handling(self):
        fake_st = SimpleNamespace(session_state={"resume_text": "existing"})
        with patch.dict("sys.modules", {"streamlit": fake_st}):
            ensure_session_state()
        assert fake_st.session_state["resume_text"] == "existing"
        assert fake_st.session_state["analysis_done"] is False
        assert fake_st.session_state["report"] is None

    def test_sanitize_filename_slug(self):
        assert sanitize_filename_slug("../../Alice & Bob!") == "alice_bob"
        assert sanitize_filename_slug("", default="candidate") == "candidate"


# ---------------------------------------------------------------------------
# 17: Report Generation & PDF Fallback
# ---------------------------------------------------------------------------

class TestReportGeneration:
    def test_report_generation_json_and_pdf_with_xml_chars(self):
        analysis = AnalysisResult(
            candidate_name="Alice & Bob <Lead>",
            job_title="R&D Engineer > Senior",
            skills_score=85,
            experience_score=80,
            education_score=90,
            project_score=75,
            matched_skills=["Python & FastAPI", "C++ < 20"],
            missing_skills=["Kubernetes"],
            strengths=["Built R&D pipeline > 10x faster"],
            weaknesses=["Needs K8s & Helm"],
            recommendation="Strong hire for R&D.",
            interview_questions=["Explain Python GIL & asyncio?"],
            executive_summary="",
        )
        score = ScoringEngine().score(analysis)
        gen = ReportGenerator()
        report = gen.build_report(analysis, score)

        json_out = gen.to_json(report)
        parsed = json.loads(json_out)
        assert parsed["candidate_name"] == "Alice & Bob <Lead>"

        pdf_bytes = gen.to_pdf(report)
        assert pdf_bytes is not None
        assert pdf_bytes.startswith(b"%PDF")

    def test_summary_generation_fallback(self):
        def _boom(_inp):
            raise RuntimeError("API down")

        from langchain_core.runnables import RunnableLambda

        engine = _make_engine_with_mock(RunnableLambda(_boom))
        res = AnalysisResult(recommendation="Fallback recommendation text.")
        summary = engine._generate_summary(res, 75.0, "Good Match")
        assert summary == "Fallback recommendation text."


# ---------------------------------------------------------------------------
# 18: Optional Live Integration Test (never runs without GOOGLE_API_KEY)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_live_gemini_connectivity():
    if not os.getenv("GOOGLE_API_KEY"):
        pytest.skip("GOOGLE_API_KEY not configured; skipping live integration test.")
    engine = RAGEngine()
    assert engine._llm is not None
