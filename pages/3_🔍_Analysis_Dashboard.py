"""
Page 3 — Analysis Dashboard
Triggers the full RAG pipeline and displays animated results.
"""
from __future__ import annotations

import html
import time
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from utils import ensure_session_state, setup_logger

logger = setup_logger(__name__)
st.set_page_config(page_title="Analysis Dashboard | AI Hiring Assistant", page_icon="🔍", layout="wide")
ensure_session_state()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.ai-card { background: linear-gradient(135deg, #1a1f2e, #1e2438); border: 1px solid rgba(108,99,255,0.2);
           border-radius: 16px; padding: 20px; margin-bottom: 12px; }
.stButton > button { background: linear-gradient(135deg, #6C63FF, #8B83FF); color: white;
                     border: none; border-radius: 8px; font-weight: 600;
                     box-shadow: 0 4px 15px rgba(108,99,255,0.35); }
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1a1f2e, #242938);
    border: 1px solid rgba(108,99,255,0.25); border-radius: 12px; padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom: 24px;'>
    <h1 style='font-size: 28px; font-weight: 800; color: #a78bfa; margin: 0;'>
        🔍 Analysis Dashboard
    </h1>
    <p style='color: #64748b; font-size: 14px; margin-top: 4px;'>
        AI-powered semantic matching of resume against job requirements.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Prerequisite Checks
# ─────────────────────────────────────────────────────────────────────────────
resume_text = st.session_state.get("resume_text")
jd_text = st.session_state.get("jd_text")

if not resume_text or not jd_text:
    st.warning("⚠️ Please complete both steps before running analysis.")
    col_r, col_j = st.columns(2)
    with col_r:
        if not resume_text:
            st.error("❌ No resume uploaded")
            st.page_link("pages/1_📄_Resume_Upload.py", label="📄 Upload Resume →")
        else:
            st.success("✅ Resume ready")
    with col_j:
        if not jd_text:
            st.error("❌ No job description added")
            st.page_link("pages/2_💼_Job_Description.py", label="💼 Add JD →")
        else:
            st.success("✅ Job description ready")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Run Analysis Button
# ─────────────────────────────────────────────────────────────────────────────
analysis_done = st.session_state.get("analysis_done", False)

if not analysis_done:
    # Status cards
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        fname = html.escape(str(st.session_state.get("resume_filename") or "resume"))
        chars = len(resume_text)
        st.markdown(f"""
        <div class='ai-card'>
            <div style='font-size: 12px; color: #64748b;'>RESUME READY</div>
            <div style='font-weight: 700; color: #22c55e; font-size: 15px; margin-top: 4px;'>✅ {fname}</div>
            <div style='font-size: 12px; color: #94a3b8;'>{chars:,} characters extracted</div>
        </div>
        """, unsafe_allow_html=True)
    with col_s2:
        jd_title = "Job Description"
        if st.session_state.get("jd_parsed"):
            jd_title = st.session_state["jd_parsed"].job_title
        st.markdown(f"""
        <div class='ai-card'>
            <div style='font-size: 12px; color: #64748b;'>JD READY</div>
            <div style='font-weight: 700; color: #22c55e; font-size: 15px; margin-top: 4px;'>✅ {html.escape(jd_title)}</div>
            <div style='font-size: 12px; color: #94a3b8;'>{len(jd_text):,} characters</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <div style='font-size: 14px; color: #64748b; margin-bottom: 16px;'>
            The AI will analyze skills, experience, education, and project relevance
            using Gemini 2.5 Pro + FAISS semantic search.
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        run_clicked = st.button(
            "🚀 Run AI Analysis",
            use_container_width=True,
            type="primary",
            key="run_analysis_btn",
        )

    if run_clicked:
        # ── Progress UI ───────────────────────────────────────────────
        progress_container = st.container()
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
            step_detail = st.empty()

            steps_text = [
                "🧹 Cleaning and preparing documents…",
                "🔢 Building FAISS semantic index…",
                "👤 Extracting candidate profile from resume…",
                "📋 Parsing job description requirements…",
                "🤖 Running Gemini AI matching analysis…",
                "📝 Generating executive summary…",
            ]
            total_steps = len(steps_text)

            def update_progress(step: int, total: int, msg: str) -> None:
                safe_total = max(total, 1)
                pct = max(0, min(100, int((step / safe_total) * 100)))
                idx = min(max(step - 1, 0), len(steps_text) - 1)
                progress_bar.progress(pct)
                status_text.markdown(f"**Step {step}/{safe_total}:** {steps_text[idx]}")
                step_detail.markdown(f"<small style='color:#64748b;'>{html.escape(msg)}</small>", unsafe_allow_html=True)

            try:
                from rag_engine import RAGEngine
                from scoring_engine import ScoringEngine
                from report_generator import ReportGenerator

                engine = RAGEngine()
                result = engine.analyze(
                    resume_text=resume_text,
                    jd_text=jd_text,
                    progress_callback=update_progress,
                )

                scorer = ScoringEngine()
                match_score = scorer.score(result)

                gen = ReportGenerator()
                report = gen.build_report(result, match_score)

                st.session_state["analysis_result"] = result
                st.session_state["match_score"] = match_score
                st.session_state["report"] = report
                st.session_state["analysis_done"] = True

                progress_bar.progress(100)
                status_text.markdown("**✅ Analysis Complete!**")
                step_detail.empty()
                time.sleep(0.5)
                st.rerun()

            except ValueError as ve:
                st.error(f"❌ Validation error: {ve}")
            except Exception as exc:
                logger.exception("Analysis failed")
                st.error(f"❌ Analysis failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Results Display
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.get("analysis_done") and st.session_state.get("match_score"):
    score = st.session_state["match_score"]
    result = st.session_state["analysis_result"]
    report = st.session_state["report"]

    # ── Overall Score Hero ────────────────────────────────────────────
    color = score.score_color
    decision = score.hiring_decision

    st.markdown(f"""
    <div style='background: linear-gradient(135deg, #0f1423 0%, #1a1035 40%, #0f2042 100%);
                border-radius: 20px; padding: 32px; text-align: center; margin-bottom: 24px;
                border: 1px solid rgba(108,99,255,0.3);'>
        <div style='font-size: 13px; color: #64748b; letter-spacing: 2px; text-transform: uppercase;
                    margin-bottom: 8px;'>OVERALL MATCH SCORE</div>
        <div style='font-size: 80px; font-weight: 900; color: {color}; line-height: 1;
                    text-shadow: 0 0 40px {color}66;'>
            {score.overall_score:.0f}
        </div>
        <div style='font-size: 14px; color: #94a3b8; margin-top: 4px;'>out of 100</div>
        <div style='margin-top: 12px;'>
            <span style='display: inline-block; padding: 8px 24px; border-radius: 999px;
                         background: {color}22; border: 2px solid {color};
                         color: {color}; font-weight: 700; font-size: 16px; letter-spacing: 1px;'>
                {score.grade} · {decision}
            </span>
        </div>
        <div style='font-size: 13px; color: #475569; margin-top: 12px;'>
            {html.escape(result.candidate_name)} → {html.escape(result.job_title)}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Score Metrics ─────────────────────────────────────────────────
    st.markdown("### 📊 Score Breakdown")
    m1, m2, m3, m4 = st.columns(4)

    metrics = [
        (m1, "🎯 Skills", score.skills_score, "40% weight"),
        (m2, "💼 Experience", score.experience_score, "30% weight"),
        (m3, "🚀 Projects", score.project_score, "20% weight"),
        (m4, "🎓 Education", score.education_score, "10% weight"),
    ]
    for col, label, val, delta in metrics:
        with col:
            st.metric(label=label, value=f"{val:.0f}/100", delta=delta, delta_color="off")

    st.markdown("---")

    # ── Charts Row ────────────────────────────────────────────────────
    col_radar, col_bar = st.columns([1, 1], gap="large")

    with col_radar:
        st.markdown("#### 🕸️ Competency Radar")
        categories = ["Skills", "Experience", "Projects", "Education"]
        values = [score.skills_score, score.experience_score, score.project_score, score.education_score]

        fig_radar = go.Figure(data=go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor="rgba(108, 99, 255, 0.2)",
            line=dict(color="#6C63FF", width=2),
            marker=dict(color="#a78bfa", size=8),
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#64748b", size=10)),
                angularaxis=dict(tickfont=dict(color="#e2e8f0", size=12)),
                bgcolor="rgba(26, 31, 46, 0.8)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(t=20, b=20, l=40, r=40),
            height=300,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_bar:
        st.markdown("#### 📊 Score vs. Benchmark")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            name="Your Score",
            x=categories,
            y=values,
            marker=dict(
                color=["#6C63FF", "#8b5cf6", "#a78bfa", "#60a5fa"],
                opacity=0.9,
            ),
            text=[f"{v:.0f}" for v in values],
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=12),
        ))
        fig_bar.add_trace(go.Bar(
            name="Benchmark (70)",
            x=categories,
            y=[70, 70, 70, 70],
            marker=dict(color="rgba(255,255,255,0.08)"),
            text=["70", "70", "70", "70"],
            textposition="outside",
            textfont=dict(color="#475569", size=10),
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            barmode="group",
            yaxis=dict(range=[0, 115], gridcolor="rgba(255,255,255,0.05)", tickfont=dict(size=10)),
            xaxis=dict(tickfont=dict(size=12)),
            legend=dict(orientation="h", y=1.1),
            margin=dict(t=30, b=20, l=20, r=20),
            height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # ── Skills Donut ──────────────────────────────────────────────────
    col_donut, col_skills_lists = st.columns([1, 2], gap="large")

    with col_donut:
        st.markdown("#### 🍩 Skill Match Ratio")
        matched = len(result.matched_skills)
        missing = len(result.missing_skills)
        bonus = len(result.bonus_skills)
        total_visible = matched + missing + max(bonus, 0)

        if total_visible > 0:
            fig_donut = go.Figure(data=[go.Pie(
                labels=["Matched", "Missing", "Bonus Skills"],
                values=[matched, missing, bonus],
                hole=0.6,
                marker=dict(colors=["#22c55e", "#ef4444", "#6C63FF"]),
                textfont=dict(size=12, color="white"),
                hovertemplate="%{label}: %{value} skills<extra></extra>",
            )])
            fig_donut.add_annotation(
                text=f"{matched}/{matched+missing}",
                x=0.5, y=0.55, font_size=20, font_color="#22c55e",
                showarrow=False, font_family="Inter",
            )
            fig_donut.add_annotation(
                text="matched",
                x=0.5, y=0.4, font_size=11, font_color="#64748b",
                showarrow=False,
            )
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend=dict(orientation="h", y=-0.1, font=dict(color="#94a3b8", size=11)),
                margin=dict(t=10, b=10, l=10, r=10),
                height=280,
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No skill breakdown data available.")

    with col_skills_lists:
        st.markdown("#### 🎯 Skill Analysis")

        tab_matched, tab_missing, tab_bonus = st.tabs(
            [f"✅ Matched ({len(result.matched_skills)})",
             f"⚠️ Missing ({len(result.missing_skills)})",
             f"⭐ Bonus ({len(result.bonus_skills)})"]
        )

        with tab_matched:
            if result.matched_skills:
                cols = st.columns(3)
                for i, skill in enumerate(result.matched_skills):
                    with cols[i % 3]:
                        st.markdown(f"""<div style='background:rgba(34,197,94,0.1); border:1px solid rgba(34,197,94,0.3);
                                      padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600;
                                      color:#22c55e; margin-bottom:6px;'>✅ {html.escape(skill)}</div>""", unsafe_allow_html=True)
            else:
                st.info("No specific matched skills identified.")

        with tab_missing:
            if result.missing_skills:
                cols = st.columns(3)
                for i, skill in enumerate(result.missing_skills):
                    with cols[i % 3]:
                        st.markdown(f"""<div style='background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.3);
                                      padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600;
                                      color:#ef4444; margin-bottom:6px;'>⚠️ {html.escape(skill)}</div>""", unsafe_allow_html=True)
            else:
                st.success("No missing skills detected — great match!")

        with tab_bonus:
            if result.bonus_skills:
                cols = st.columns(3)
                for i, skill in enumerate(result.bonus_skills):
                    with cols[i % 3]:
                        st.markdown(f"""<div style='background:rgba(108,99,255,0.1); border:1px solid rgba(108,99,255,0.3);
                                      padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600;
                                      color:#a78bfa; margin-bottom:6px;'>⭐ {html.escape(skill)}</div>""", unsafe_allow_html=True)
            else:
                st.info("No extra bonus skills identified.")

    st.markdown("---")

    # ── Progress Bars ─────────────────────────────────────────────────
    st.markdown("### 📈 Dimension Progress")

    for label, value, weight, color_hex in [
        ("🎯 Skills Match", score.skills_score, "40%", "#6C63FF"),
        ("💼 Experience Match", score.experience_score, "30%", "#8b5cf6"),
        ("🚀 Project Relevance", score.project_score, "20%", "#a78bfa"),
        ("🎓 Education Fit", score.education_score, "10%", "#60a5fa"),
    ]:
        col_l, col_p, col_v = st.columns([2, 5, 1])
        with col_l:
            st.markdown(f"<div style='padding-top:8px; font-size:13px; font-weight:600; color:#e2e8f0;'>{label}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:11px; color:#475569;'>Weight: {weight}</div>", unsafe_allow_html=True)
        with col_p:
            st.progress(int(value) / 100)
        with col_v:
            st.markdown(f"<div style='padding-top:8px; font-weight:700; color:{color_hex}; font-size:16px;'>{value:.0f}</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Strengths & Weaknesses ────────────────────────────────────────
    col_str, col_weak = st.columns([1, 1], gap="large")

    with col_str:
        st.markdown("#### 💪 Candidate Strengths")
        for strength in result.strengths[:5]:
            st.markdown(f"""
            <div style='display:flex; gap:10px; align-items:flex-start; margin-bottom:10px;
                        padding:12px; background:rgba(34,197,94,0.08); border-radius:10px;
                        border-left:3px solid #22c55e;'>
                <span style='font-size:16px;'>✅</span>
                <span style='font-size:13px; color:#e2e8f0;'>{html.escape(strength)}</span>
            </div>
            """, unsafe_allow_html=True)

    with col_weak:
        st.markdown("#### 🔧 Areas for Improvement")
        for weakness in result.weaknesses[:5]:
            st.markdown(f"""
            <div style='display:flex; gap:10px; align-items:flex-start; margin-bottom:10px;
                        padding:12px; background:rgba(239,68,68,0.08); border-radius:10px;
                        border-left:3px solid #ef4444;'>
                <span style='font-size:16px;'>⚠️</span>
                <span style='font-size:13px; color:#e2e8f0;'>{html.escape(weakness)}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Recommendation Banner ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🏆 Hiring Recommendation")
    st.markdown(f"""
    <div style='background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(96,165,250,0.1));
                border: 1px solid rgba(108,99,255,0.35); border-radius: 16px; padding: 24px;'>
        <div style='display:flex; align-items:center; gap:12px; margin-bottom:12px;'>
            <span style='font-size:28px;'>{"🟢" if score.overall_score >= 70 else "🟡" if score.overall_score >= 50 else "🔴"}</span>
            <span style='font-size:18px; font-weight:700; color:{color};'>{decision}</span>
        </div>
        <p style='color:#94a3b8; font-size:14px; line-height:1.7; margin:0;'>{html.escape(result.recommendation or "—")}</p>
    </div>
    """, unsafe_allow_html=True)

    # ── CTA ───────────────────────────────────────────────────────────
    st.markdown("---")
    col_re, col_report = st.columns(2)
    with col_re:
        if st.button("🔄 Re-run Analysis", use_container_width=True):
            st.session_state["analysis_done"] = False
            st.session_state["analysis_result"] = None
            st.session_state["match_score"] = None
            st.session_state["report"] = None
            st.rerun()
    with col_report:
        st.page_link("pages/4_📊_Match_Report.py", label="📊 View Full Report →", use_container_width=True)
