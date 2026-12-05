"""
Page 4 — Match Report
Full structured recruiter report with export options.
"""
from __future__ import annotations

import html
import json
import streamlit as st
import pandas as pd

from utils import ensure_session_state, sanitize_filename_slug

st.set_page_config(page_title="Match Report | AI Hiring Assistant", page_icon="📊", layout="wide")
ensure_session_state()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.ai-card { background: linear-gradient(135deg, #1a1f2e, #1e2438); border: 1px solid rgba(108,99,255,0.2);
           border-radius: 16px; padding: 20px; margin-bottom: 12px; }
.report-section { background: rgba(26,31,46,0.6); border: 1px solid rgba(108,99,255,0.15);
                  border-radius: 12px; padding: 20px; margin-bottom: 16px; }
.stButton > button { background: linear-gradient(135deg, #6C63FF, #8B83FF); color: white;
                     border: none; border-radius: 8px; font-weight: 600; }
.stDownloadButton > button { background: linear-gradient(135deg, #0f766e, #0d9488); color: white;
                              border: none; border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom: 24px;'>
    <h1 style='font-size: 28px; font-weight: 800; color: #a78bfa; margin: 0;'>
        📊 Match Report
    </h1>
    <p style='color: #64748b; font-size: 14px; margin-top: 4px;'>
        Complete AI-generated recruiter report with all insights and recommendations.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Guard
# ─────────────────────────────────────────────────────────────────────────────
if (
    not st.session_state.get("analysis_done")
    or not st.session_state.get("report")
    or not st.session_state.get("match_score")
):
    st.warning("⚠️ No analysis results yet. Please run the analysis first.")
    st.page_link("pages/3_🔍_Analysis_Dashboard.py", label="🔍 Go to Analysis Dashboard →")
    st.stop()

report = st.session_state["report"]
score = st.session_state["match_score"]
result = st.session_state["analysis_result"]

# ─────────────────────────────────────────────────────────────────────────────
# Report Header
# ─────────────────────────────────────────────────────────────────────────────
color = score.score_color
contact = report.get("candidate_contact") or {}
contact_parts = []
if contact.get("email"):
    contact_parts.append(f"📧 {html.escape(str(contact['email']))}")
if contact.get("phone"):
    contact_parts.append(f"📞 {html.escape(str(contact['phone']))}")
if contact.get("location"):
    contact_parts.append(f"📍 {html.escape(str(contact['location']))}")
contact_html = (
    f"<div style='font-size: 12px; color: #475569; margin-top: 8px;'>{'&nbsp;&nbsp;'.join(contact_parts)}</div>"
    if contact_parts
    else ""
)
exec_summary_html = html.escape(str(report.get("executive_summary") or report.get("recommendation") or "—"))

st.markdown(f"""
<div class='ai-card' style='background: linear-gradient(135deg, #0f1423, #1a1035, #0f2042);
     border: 1px solid rgba(108,99,255,0.35);'>
    <div style='display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 16px;'>
        <div>
            <div style='font-size: 24px; font-weight: 800; color: #e2e8f0;'>
                {html.escape(str(report.get("candidate_name", "Unknown")))}
            </div>
            <div style='font-size: 14px; color: #64748b; margin-top: 4px;'>
                Applying for: <span style='color: #a78bfa; font-weight: 600;'>{html.escape(str(report.get("job_title", "Unknown Position")))}</span>
            </div>
            {contact_html}
        </div>
        <div style='text-align: center;'>
            <div style='font-size: 56px; font-weight: 900; color: {color}; line-height: 1;
                        text-shadow: 0 0 30px {color}55;'>
                {report["overall_score"]:.0f}
            </div>
            <div style='font-size: 12px; color: #64748b;'>Overall Score</div>
            <div style='font-size: 14px; font-weight: 700; color: {color}; margin-top: 4px;'>
                {html.escape(str(report["grade"]))} · {html.escape(str(report["hiring_decision"]))}
            </div>
        </div>
    </div>
    <div style='margin-top: 16px; font-size: 13px; color: #94a3b8; line-height: 1.7;
                padding-top: 16px; border-top: 1px solid rgba(108,99,255,0.2);'>
        <b style='color: #a78bfa;'>Executive Summary:</b><br>
        {exec_summary_html}
    </div>
    <div style='margin-top: 10px; font-size: 11px; color: #475569;'>
        Generated: {report["report_metadata"]["generated_at"][:16].replace("T", " ")} &nbsp;|&nbsp;
        App: {report["report_metadata"]["app_name"]} v{report["report_metadata"]["app_version"]}
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Score Table
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎯 Detailed Score Breakdown")

score_data = {
    "Component": ["Skills Match", "Experience Match", "Project Relevance", "Education Fit", "**OVERALL**"],
    "Score": [
        f"{report['skills_score']:.0f}/100",
        f"{report['experience_score']:.0f}/100",
        f"{report['project_score']:.0f}/100",
        f"{report['education_score']:.0f}/100",
        f"**{report['overall_score']:.0f}/100**",
    ],
    "Weight": ["40%", "30%", "20%", "10%", "100%"],
    "Contribution": [
        f"{report['skills_score'] * 0.4:.1f}",
        f"{report['experience_score'] * 0.3:.1f}",
        f"{report['project_score'] * 0.2:.1f}",
        f"{report['education_score'] * 0.1:.1f}",
        f"**{report['overall_score']:.1f}**",
    ],
}
df_score = pd.DataFrame(score_data)
st.dataframe(df_score, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# Skills
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🛠️ Skills Analysis")

col_s1, col_s2, col_s3 = st.columns(3)

with col_s1:
    st.markdown("#### ✅ Matched Skills")
    if report.get("matched_skills"):
        df_matched = pd.DataFrame({"Skill": report["matched_skills"]})
        st.dataframe(df_matched, use_container_width=True, hide_index=True)
    else:
        st.info("None identified")

with col_s2:
    st.markdown("#### ⚠️ Missing Skills")
    if report.get("missing_skills"):
        df_missing = pd.DataFrame({"Missing Skill": report["missing_skills"]})
        st.dataframe(df_missing, use_container_width=True, hide_index=True)
    else:
        st.success("No gaps detected!")

with col_s3:
    st.markdown("#### ⭐ Bonus Skills")
    if report.get("bonus_skills"):
        df_bonus = pd.DataFrame({"Bonus Skill": report["bonus_skills"]})
        st.dataframe(df_bonus, use_container_width=True, hide_index=True)
    else:
        st.info("None identified")

# ─────────────────────────────────────────────────────────────────────────────
# Detailed Analysis Sections
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔬 Detailed Analysis")

tab_skills, tab_exp, tab_edu, tab_proj = st.tabs(
    ["🎯 Skills", "💼 Experience", "🎓 Education", "🚀 Projects"]
)

with tab_skills:
    st.markdown(report.get("skill_analysis") or "_No detailed analysis available._")

with tab_exp:
    st.markdown(report.get("experience_analysis") or "_No detailed analysis available._")

with tab_edu:
    st.markdown(report.get("education_analysis") or "_No detailed analysis available._")

with tab_proj:
    st.markdown(report.get("project_analysis") or "_No detailed analysis available._")

# ─────────────────────────────────────────────────────────────────────────────
# Strengths & Weaknesses
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
col_str, col_weak = st.columns(2, gap="large")

with col_str:
    st.markdown("### 💪 Strengths")
    for i, s in enumerate(report.get("strengths", []), 1):
        st.markdown(f"""
        <div style='padding: 10px 14px; background: rgba(34,197,94,0.08);
                    border-left: 3px solid #22c55e; border-radius: 6px; margin-bottom: 8px;
                    font-size: 13px; color: #e2e8f0;'>
            <b style='color:#22c55e;'>{i}.</b> {html.escape(str(s))}
        </div>
        """, unsafe_allow_html=True)

with col_weak:
    st.markdown("### 🔧 Areas for Improvement")
    for i, w in enumerate(report.get("weaknesses", []), 1):
        st.markdown(f"""
        <div style='padding: 10px 14px; background: rgba(239,68,68,0.08);
                    border-left: 3px solid #ef4444; border-radius: 6px; margin-bottom: 8px;
                    font-size: 13px; color: #e2e8f0;'>
            <b style='color:#ef4444;'>{i}.</b> {html.escape(str(w))}
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Improvement Suggestions
# ─────────────────────────────────────────────────────────────────────────────
if report.get("improvement_suggestions"):
    st.markdown("---")
    st.markdown("### 💡 Improvement Suggestions for Candidate")
    for i, sug in enumerate(report["improvement_suggestions"], 1):
        st.markdown(f"""
        <div style='padding: 10px 14px; background: rgba(96,165,250,0.08);
                    border-left: 3px solid #60a5fa; border-radius: 6px; margin-bottom: 8px;
                    font-size: 13px; color: #e2e8f0;'>
            <b style='color:#60a5fa;'>💡 {i}.</b> {html.escape(str(sug))}
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Interview Questions
# ─────────────────────────────────────────────────────────────────────────────
if report.get("interview_questions"):
    st.markdown("---")
    st.markdown("### ❓ Suggested Interview Questions")
    for i, q in enumerate(report["interview_questions"], 1):
        with st.expander(f"Question {i}: {q[:60]}…" if len(q) > 60 else f"Question {i}: {q}"):
            st.markdown(f"**{q}**")
            st.markdown("*Use this question to probe the candidate's depth of knowledge in this area.*")

# ─────────────────────────────────────────────────────────────────────────────
# Red Flags & Positive Signals
# ─────────────────────────────────────────────────────────────────────────────
col_rf, col_ps = st.columns(2, gap="large")

with col_rf:
    if report.get("red_flags"):
        st.markdown("### 🚩 Red Flags")
        for flag in report["red_flags"]:
            st.warning(f"🚩 {flag}")

with col_ps:
    if report.get("positive_signals"):
        st.markdown("### ✨ Positive Signals")
        for signal in report["positive_signals"]:
            st.success(f"✨ {signal}")

# ─────────────────────────────────────────────────────────────────────────────
# Hiring Decision Card
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🏆 Final Hiring Recommendation")

decision_icons = {
    "Strong Match": "🟢",
    "Good Match": "🟢",
    "Partial Match": "🟡",
    "Weak Match": "🟠",
    "Not a Match": "🔴",
}
icon = decision_icons.get(report["hiring_decision"], "⚪")

st.markdown(f"""
<div style='background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(96,165,250,0.08));
            border: 2px solid {color}55; border-radius: 20px; padding: 28px;'>
    <div style='display: flex; align-items: center; gap: 16px; margin-bottom: 16px;'>
        <div style='font-size: 40px;'>{icon}</div>
        <div>
            <div style='font-size: 22px; font-weight: 800; color: {color};'>{report["hiring_decision"]}</div>
            <div style='font-size: 13px; color: #64748b;'>Score: {report["overall_score"]:.0f}/100 · Grade: {report["grade"]}</div>
        </div>
    </div>
    <p style='color: #94a3b8; font-size: 14px; line-height: 1.8; margin: 0;'>
        {html.escape(str(report.get("recommendation") or "—"))}
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Export Section
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📥 Export Report")

col_json, col_pdf, col_rerun = st.columns(3)

from report_generator import ReportGenerator
gen = ReportGenerator()
json_str = gen.to_json(report)
candidate_slug = sanitize_filename_slug(report.get("candidate_name"), max_len=20, default="candidate")

with col_json:
    st.download_button(
        label="⬇️ Download JSON Report",
        data=json_str,
        file_name=f"report_{candidate_slug}.json",
        mime="application/json",
        use_container_width=True,
    )

with col_pdf:
    pdf_bytes = gen.to_pdf(report)
    if pdf_bytes:
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name=f"report_{candidate_slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.info("PDF export requires `reportlab` package.")

with col_rerun:
    if st.button("🔄 New Analysis", use_container_width=True):
        for key in ["resume_text", "resume_filename", "jd_text", "jd_parsed",
                    "analysis_result", "match_score", "report", "analysis_done"]:
            st.session_state[key] = None
        st.session_state["analysis_done"] = False
        st.switch_page("app.py")

# ─────────────────────────────────────────────────────────────────────────────
# Raw JSON Viewer
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("🔧 View Raw JSON Output"):
    st.code(json_str, language="json")
