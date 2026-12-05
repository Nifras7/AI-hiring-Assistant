"""
report_generator.py — Formats analysis results into deliverable reports.

Produces:
  - Structured dict for Streamlit UI rendering
  - JSON string for download
  - PDF bytes via ReportLab (optional, graceful fallback if not installed)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING

from config import APP_NAME, APP_VERSION
from utils import get_hiring_decision, get_score_color

if TYPE_CHECKING:
    from rag_engine import AnalysisResult
    from scoring_engine import MatchScore

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Converts AnalysisResult + MatchScore into formatted reports.

    Usage:
        gen = ReportGenerator()
        report = gen.build_report(analysis_result, match_score)
        json_str = gen.to_json(report)
        pdf_bytes = gen.to_pdf(report)   # optional
    """

    def build_report(
        self,
        analysis: "AnalysisResult",
        score: "MatchScore",
    ) -> dict:
        """
        Build a comprehensive report dictionary for UI rendering and export.

        Returns a nested dict matching the spec:
        {
          "candidate_name", "overall_score", "skills_score", ...
          "matched_skills", "missing_skills", "strengths", "weaknesses",
          "recommendation", "hiring_decision", "report_metadata", ...
        }
        """
        report = {
            # ── Identity ──────────────────────────────────────────────
            "candidate_name": analysis.candidate_name,
            "job_title": analysis.job_title,

            # ── Scores ───────────────────────────────────────────────
            "overall_score": round(score.overall_score, 1),
            "skills_score": round(score.skills_score, 1),
            "experience_score": round(score.experience_score, 1),
            "education_score": round(score.education_score, 1),
            "project_score": round(score.project_score, 1),
            "grade": score.grade,
            "score_breakdown": score.breakdown,

            # ── Skills ───────────────────────────────────────────────
            "matched_skills": analysis.matched_skills,
            "missing_skills": analysis.missing_skills,
            "bonus_skills": analysis.bonus_skills,

            # ── Qualitative ──────────────────────────────────────────
            "strengths": analysis.strengths,
            "weaknesses": analysis.weaknesses,
            "improvement_suggestions": analysis.improvement_suggestions,

            # ── Detailed Analysis ────────────────────────────────────
            "skill_analysis": analysis.skill_analysis,
            "experience_analysis": analysis.experience_analysis,
            "education_analysis": analysis.education_analysis,
            "project_analysis": analysis.project_analysis,

            # ── Hiring Output ────────────────────────────────────────
            "recommendation": analysis.recommendation,
            "hiring_decision": score.hiring_decision,
            "score_color": score.score_color,
            "interview_questions": analysis.interview_questions,
            "red_flags": analysis.red_flags,
            "positive_signals": analysis.positive_signals,
            "executive_summary": analysis.executive_summary,

            # ── Metadata ─────────────────────────────────────────────
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "app_version": APP_VERSION,
                "app_name": APP_NAME,
                "score_weights": {
                    "skills": "40%",
                    "experience": "30%",
                    "projects": "20%",
                    "education": "10%",
                },
            },
        }

        # Add candidate contact info if available
        if analysis.candidate_info:
            ci = analysis.candidate_info
            report["candidate_contact"] = {
                "email": ci.email,
                "phone": ci.phone,
                "location": ci.location,
                "linkedin": ci.linkedin,
                "github": ci.github,
            }
            report["candidate_details"] = {
                "total_experience_years": ci.total_experience_years,
                "education": ci.education,
                "certifications": ci.certifications,
                "technical_skills": ci.technical_skills,
                "soft_skills": ci.soft_skills,
            }

        return report

    # ------------------------------------------------------------------
    # Export: JSON
    # ------------------------------------------------------------------

    def to_json(self, report: dict, indent: int = 2) -> str:
        """Serialize the report dict to a formatted JSON string."""
        return json.dumps(report, indent=indent, ensure_ascii=False, default=str)

    # ------------------------------------------------------------------
    # Export: PDF (via ReportLab)
    # ------------------------------------------------------------------

    def to_pdf(self, report: dict) -> bytes | None:
        """
        Generate a PDF report using ReportLab.
        Returns None if ReportLab is not installed (graceful degradation).
        """
        try:
            return self._build_pdf(report)
        except ImportError:
            logger.warning("reportlab not installed — PDF export unavailable.")
            return None
        except Exception as exc:
            logger.error("PDF generation failed: %s", exc)
            return None

    def _build_pdf(self, report: dict) -> bytes:
        """Build the PDF bytes using ReportLab platypus."""
        import io
        from xml.sax.saxutils import escape as xml_escape
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            HRFlowable,
        )

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            leftMargin=2.5 * cm,
            rightMargin=2.5 * cm,
        )

        styles = getSampleStyleSheet()
        PURPLE = colors.HexColor("#6C63FF")
        DARK = colors.HexColor("#1A1F2E")

        title_style = ParagraphStyle(
            "Title", parent=styles["Title"],
            textColor=PURPLE, fontSize=18, spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "H2", parent=styles["Heading2"],
            textColor=DARK, fontSize=13, spaceBefore=12, spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "Body", parent=styles["Normal"],
            fontSize=10, spaceAfter=4,
        )

        story = []

        def _esc(val: object, default: str = "—") -> str:
            if val is None or val == "":
                return default
            return xml_escape(str(val))

        # ── Header ───────────────────────────────────────────────────
        story.append(Paragraph(f"🤖 {_esc(APP_NAME)}", title_style))
        story.append(Paragraph("AI-Powered Resume Screening Report", styles["Heading3"]))
        story.append(HRFlowable(width="100%", color=PURPLE, thickness=2))
        story.append(Spacer(1, 0.3 * cm))

        # ── Candidate & Score ────────────────────────────────────────
        candidate_name = _esc(report.get("candidate_name"), "Unknown Candidate")
        job_title = _esc(report.get("job_title"), "Unknown Position")
        overall = float(report.get("overall_score", 0) or 0)
        skills_sc = float(report.get("skills_score", 0) or 0)
        exp_sc = float(report.get("experience_score", 0) or 0)
        proj_sc = float(report.get("project_score", 0) or 0)
        edu_sc = float(report.get("education_score", 0) or 0)
        grade = _esc(report.get("grade"), "N/A")
        decision = _esc(report.get("hiring_decision"), "N/A")

        story.append(Paragraph(f"Candidate: <b>{candidate_name}</b>", body_style))
        story.append(Paragraph(f"Position: <b>{job_title}</b>", body_style))
        story.append(Paragraph(
            f"Overall Score: <b>{overall:.1f}/100</b> ({grade}) — {decision}",
            body_style,
        ))
        story.append(Spacer(1, 0.3 * cm))

        # ── Score Table ───────────────────────────────────────────────
        story.append(Paragraph("Score Breakdown", h2_style))
        score_data = [
            ["Component", "Score", "Weight", "Contribution"],
            ["Skills", f"{skills_sc:.0f}", "40%", f"{skills_sc * 0.4:.1f}"],
            ["Experience", f"{exp_sc:.0f}", "30%", f"{exp_sc * 0.3:.1f}"],
            ["Projects", f"{proj_sc:.0f}", "20%", f"{proj_sc * 0.2:.1f}"],
            ["Education", f"{edu_sc:.0f}", "10%", f"{edu_sc * 0.1:.1f}"],
            ["TOTAL", f"{overall:.0f}", "100%", f"{overall:.1f}"],
        ]
        score_table = Table(score_data, colWidths=[5 * cm, 3 * cm, 3 * cm, 3 * cm])
        score_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E8E6FF")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#F5F5FF")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(score_table)
        story.append(Spacer(1, 0.4 * cm))

        # ── Executive Summary ────────────────────────────────────────
        if report.get("executive_summary"):
            story.append(Paragraph("Executive Summary", h2_style))
            story.append(Paragraph(_esc(report.get("executive_summary")), body_style))

        # ── Skills ───────────────────────────────────────────────────
        story.append(Paragraph("Matched Skills", h2_style))
        matched = ", ".join(_esc(s, "") for s in (report.get("matched_skills") or [])) or "None identified"
        story.append(Paragraph(f"✅ {matched}", body_style))

        story.append(Paragraph("Missing Skills", h2_style))
        missing = ", ".join(_esc(s, "") for s in (report.get("missing_skills") or [])) or "None identified"
        story.append(Paragraph(f"⚠️ {missing}", body_style))

        # ── Strengths & Weaknesses ───────────────────────────────────
        story.append(Paragraph("Strengths", h2_style))
        for s in (report.get("strengths") or []):
            story.append(Paragraph(f"• {_esc(s)}", body_style))

        story.append(Paragraph("Areas for Improvement", h2_style))
        for w in (report.get("weaknesses") or []):
            story.append(Paragraph(f"• {_esc(w)}", body_style))

        # ── Recommendation ───────────────────────────────────────────
        story.append(Paragraph("Recruiter Recommendation", h2_style))
        story.append(Paragraph(_esc(report.get("recommendation")), body_style))

        # ── Interview Questions ──────────────────────────────────────
        if report.get("interview_questions"):
            story.append(Paragraph("Suggested Interview Questions", h2_style))
            for i, q in enumerate(report["interview_questions"], 1):
                story.append(Paragraph(f"{i}. {_esc(q)}", body_style))

        # ── Footer ───────────────────────────────────────────────────
        gen_date = str(report.get("report_metadata", {}).get("generated_at", ""))[:10]
        story.append(Spacer(1, 0.5 * cm))
        story.append(HRFlowable(width="100%", color=colors.grey, thickness=0.5))
        story.append(Paragraph(
            f"Generated by {_esc(APP_NAME)} v{_esc(APP_VERSION)} on {_esc(gen_date, 'N/A')}",
            ParagraphStyle("footer", parent=styles["Normal"], fontSize=8, textColor=colors.grey),
        ))

        doc.build(story)
        return buffer.getvalue()
