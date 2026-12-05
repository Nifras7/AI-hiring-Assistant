"""
scoring_engine.py — Weighted scoring system for resume-JD match quality.

Applies the formula:
    Final Score = (skills×0.40) + (experience×0.30) + (projects×0.20) + (education×0.10)

Provides additional scoring breakdowns, grade letters, and recommendation labels.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from config import SCORE_WEIGHTS
from utils import clamp, get_hiring_decision, get_score_color

logger = logging.getLogger(__name__)


@dataclass
class MatchScore:
    """Complete scoring result for a resume–JD match."""

    # Component scores
    skills_score: float
    experience_score: float
    education_score: float
    project_score: float

    # Calculated
    overall_score: float
    grade: str
    hiring_decision: str
    score_color: str

    # Weights used
    weights: dict

    # Breakdown (weighted contribution per component)
    breakdown: dict

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 1),
            "skills_score": round(self.skills_score, 1),
            "experience_score": round(self.experience_score, 1),
            "education_score": round(self.education_score, 1),
            "project_score": round(self.project_score, 1),
            "grade": self.grade,
            "hiring_decision": self.hiring_decision,
            "breakdown": {k: round(v, 1) for k, v in self.breakdown.items()},
        }


class ScoringEngine:
    """
    Applies the weighted scoring formula to an AnalysisResult.

    Usage:
        engine = ScoringEngine()
        score = engine.score(analysis_result)
    """

    # Grade boundaries
    GRADE_MAP: list[tuple[int, str]] = [
        (90, "A+"),
        (85, "A"),
        (80, "A-"),
        (75, "B+"),
        (70, "B"),
        (65, "B-"),
        (60, "C+"),
        (55, "C"),
        (50, "C-"),
        (40, "D"),
        (0,  "F"),
    ]

    def __init__(self, weights: dict | None = None) -> None:
        self.weights = dict(weights) if weights is not None else dict(SCORE_WEIGHTS)
        for key, default_val in SCORE_WEIGHTS.items():
            self.weights.setdefault(key, default_val)
        logger.info("ScoringEngine initialized with weights: %s", self.weights)

    @staticmethod
    def _safe_component_score(analysis_result: object, attr: str) -> float:
        """Safely extract and clamp a numeric component score in [0, 100]."""
        raw = getattr(analysis_result, attr, 0)
        if raw is None:
            return 0.0
        try:
            return clamp(float(raw))
        except (TypeError, ValueError):
            return 0.0

    def score(self, analysis_result: object) -> MatchScore:
        """
        Calculate the full MatchScore from an AnalysisResult object.

        Args:
            analysis_result: AnalysisResult dataclass from RAGEngine.

        Returns:
            MatchScore with overall score, grade, and breakdown.
        """
        skills_s = self._safe_component_score(analysis_result, "skills_score")
        exp_s = self._safe_component_score(analysis_result, "experience_score")
        edu_s = self._safe_component_score(analysis_result, "education_score")
        proj_s = self._safe_component_score(analysis_result, "project_score")

        overall = self.calculate_weighted_score(analysis_result)
        grade = self._get_grade(overall)
        decision = get_hiring_decision(overall)
        color = get_score_color(overall)

        breakdown = {
            "skills_contribution": skills_s * self.weights["skills"],
            "experience_contribution": exp_s * self.weights["experience"],
            "project_contribution": proj_s * self.weights["projects"],
            "education_contribution": edu_s * self.weights["education"],
        }

        result = MatchScore(
            skills_score=skills_s,
            experience_score=exp_s,
            education_score=edu_s,
            project_score=proj_s,
            overall_score=overall,
            grade=grade,
            hiring_decision=decision,
            score_color=color,
            weights=self.weights,
            breakdown=breakdown,
        )

        logger.info(
            "Score: %.1f (%s) | Skills=%.0f Exp=%.0f Edu=%.0f Proj=%.0f",
            overall, grade, skills_s, exp_s, edu_s, proj_s,
        )
        return result

    def calculate_weighted_score(self, analysis_result: object) -> float:
        """
        Pure calculation — returns just the float overall score.
        Extracted so RAGEngine can call it without full MatchScore creation.
        """
        skills_s = self._safe_component_score(analysis_result, "skills_score")
        exp_s = self._safe_component_score(analysis_result, "experience_score")
        edu_s = self._safe_component_score(analysis_result, "education_score")
        proj_s = self._safe_component_score(analysis_result, "project_score")

        overall = (
            skills_s * self.weights["skills"]
            + exp_s * self.weights["experience"]
            + proj_s * self.weights["projects"]
            + edu_s * self.weights["education"]
        )
        return clamp(round(overall, 2))

    def _get_grade(self, score: float) -> str:
        """Map numeric score to letter grade."""
        for threshold, grade in self.GRADE_MAP:
            if score >= threshold:
                return grade
        return "F"

    @staticmethod
    def score_from_dict(data: dict) -> MatchScore:
        """
        Build a MatchScore from a plain dict (e.g., from JSON report).
        Useful for loading saved reports.
        """
        engine = ScoringEngine()

        class _Proxy:
            def __init__(self, d: dict) -> None:
                self.skills_score = d.get("skills_score", 0)
                self.experience_score = d.get("experience_score", 0)
                self.education_score = d.get("education_score", 0)
                self.project_score = d.get("project_score", 0)

        return engine.score(_Proxy(data))
