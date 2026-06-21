"""
app.py — Main Streamlit entry point for the AI Resume Screening System.

This file renders the Home page and initializes global session state.
Multi-page navigation is handled by Streamlit's pages/ directory.
"""
from __future__ import annotations

import streamlit as st
from config import APP_ICON, APP_NAME, APP_SUBTITLE, APP_VERSION
from utils import init_session_state

# ─────────────────────────────────────────────────────────────────────────────
# Page Configuration (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com",
        "Report a bug": "https://github.com",
        "About": f"**{APP_NAME}** v{APP_VERSION}\n\nAI-powered resume screening using Gemini 2.5 Pro.",
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# Global Session State Initialization
# ─────────────────────────────────────────────────────────────────────────────
init_session_state({
    "resume_text": None,        # Raw extracted text from uploaded resume
    "resume_filename": None,    # Original filename
    "jd_text": None,            # Job description text
    "jd_parsed": None,          # JobDescription Pydantic object
    "analysis_result": None,    # AnalysisResult dataclass
    "match_score": None,        # MatchScore dataclass
    "report": None,             # Full report dict
    "analysis_done": False,
})

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1423 0%, #1a1f35 100%);
    border-right: 1px solid rgba(108, 99, 255, 0.2);
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* ── Metric Cards ────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1a1f2e 0%, #242938 100%);
    border: 1px solid rgba(108, 99, 255, 0.25);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
}

/* ── Progress Bar ────────────────────────────────────────────────── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6C63FF, #a78bfa);
    border-radius: 999px;
}

/* ── Buttons ─────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF 0%, #8B83FF 100%);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    letter-spacing: 0.3px;
    transition: all 0.2s ease;
    box-shadow: 0 4px 15px rgba(108, 99, 255, 0.35);
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(108, 99, 255, 0.5);
}

/* ── File Uploader ───────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(108, 99, 255, 0.4);
    border-radius: 12px;
    background: rgba(108, 99, 255, 0.05);
    transition: border-color 0.2s;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(108, 99, 255, 0.7);
}

/* ── Cards ───────────────────────────────────────────────────────── */
.ai-card {
    background: linear-gradient(135deg, #1a1f2e 0%, #1e2438 100%);
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
}

.score-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.5px;
}

/* ── Hero Section ────────────────────────────────────────────────── */
.hero-gradient {
    background: linear-gradient(135deg, #0f1423 0%, #1a1035 40%, #0f2042 100%);
    border-radius: 20px;
    padding: 48px 40px;
    text-align: center;
    border: 1px solid rgba(108, 99, 255, 0.15);
    position: relative;
    overflow: hidden;
}

.hero-gradient::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at center, rgba(108, 99, 255, 0.08) 0%, transparent 70%);
    pointer-events: none;
}

/* ── Tab Styling ─────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px 8px 0 0;
    color: #94a3b8;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: rgba(108, 99, 255, 0.15) !important;
    color: #a78bfa !important;
    border-bottom: 2px solid #6C63FF !important;
}

/* ── Expander ────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 10px;
    background: rgba(26, 31, 46, 0.5);
}

/* ── Scrollbar ───────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0e1117; }
::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 3px; }

/* ── Divider ─────────────────────────────────────────────────────── */
hr { border-color: rgba(108, 99, 255, 0.2) !important; }

/* ── Success / Warning / Error ───────────────────────────────────── */
.stSuccess { border-left-color: #22c55e !important; }
.stWarning { border-left-color: #eab308 !important; }
.stError   { border-left-color: #ef4444 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align: center; padding: 20px 0 10px;'>
        <div style='font-size: 48px;'>🤖</div>
        <div style='font-size: 18px; font-weight: 700; color: #a78bfa; margin-top: 8px;'>
            {APP_NAME}
        </div>
        <div style='font-size: 11px; color: #64748b; margin-top: 4px;'>v{APP_VERSION}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Workflow status
    st.markdown("### 📋 Workflow Status")

    resume_ok = st.session_state.get("resume_text") is not None
    jd_ok = st.session_state.get("jd_text") is not None
    analysis_ok = st.session_state.get("analysis_done", False)

    st.markdown(f"""
    <div style='padding: 4px 0;'>
        {"✅" if resume_ok else "⬜"} Resume Uploaded<br>
        {"✅" if jd_ok else "⬜"} Job Description Added<br>
        {"✅" if analysis_ok else "⬜"} Analysis Complete
    </div>
    """, unsafe_allow_html=True)

    if analysis_ok and st.session_state.get("match_score"):
        score = st.session_state.match_score.overall_score
        color = st.session_state.match_score.score_color
        decision = st.session_state.match_score.hiring_decision
        st.markdown(f"""
        <div style='margin-top: 16px; padding: 12px; background: rgba(108,99,255,0.1);
                    border-radius: 10px; border: 1px solid rgba(108,99,255,0.25); text-align: center;'>
            <div style='font-size: 28px; font-weight: 800; color: {color};'>{score:.0f}</div>
            <div style='font-size: 11px; color: #94a3b8; margin-top: 2px;'>Match Score</div>
            <div style='font-size: 12px; font-weight: 600; color: {color}; margin-top: 4px;'>
                {decision}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Navigation guide
    st.markdown("### 🗺️ Navigation")
    st.markdown("""
    <div style='font-size: 13px; color: #94a3b8; line-height: 1.8;'>
        1. 📄 Upload Resume<br>
        2. 💼 Add Job Description<br>
        3. 🔍 Run Analysis<br>
        4. 📊 View Report
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Reset button
    if st.button("🔄 Reset Session", use_container_width=True, type="secondary"):
        for key in ["resume_text", "resume_filename", "jd_text", "jd_parsed",
                    "analysis_result", "match_score", "report", "analysis_done"]:
            st.session_state[key] = None
        st.session_state["analysis_done"] = False
        st.rerun()

    st.markdown("""
    <div style='font-size: 11px; color: #475569; text-align: center; margin-top: 16px;'>
        Powered by Gemini 2.5 Pro + LangChain
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Home Page Content
# ─────────────────────────────────────────────────────────────────────────────

# Hero Section
st.markdown("""
<div class='hero-gradient'>
    <div style='font-size: 56px; margin-bottom: 12px;'>🤖</div>
    <h1 style='font-size: 36px; font-weight: 800; background: linear-gradient(135deg, #a78bfa, #6C63FF, #60a5fa);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               background-clip: text; margin: 0 0 12px;'>
        AI Hiring Assistant
    </h1>
    <p style='font-size: 18px; color: #94a3b8; margin: 0 0 8px;'>
        Resume Screening & Job Matching System
    </p>
    <p style='font-size: 14px; color: #64748b; margin: 0;'>
        Powered by Gemini 2.5 Pro · LangChain · FAISS Semantic Search
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Feature Cards
col1, col2, col3, col4 = st.columns(4)

features = [
    ("📄", "Smart Parsing", "Extracts structured data from PDF & DOCX resumes with AI precision"),
    ("🧠", "Semantic Matching", "FAISS vector search finds deep skill alignments beyond keyword matching"),
    ("📊", "Weighted Scoring", "Calculates match scores using Skills 40% · Experience 30% · Projects 20% · Education 10%"),
    ("📋", "Hiring Reports", "Generates recruiter-ready reports with strengths, gaps, and interview questions"),
]

for col, (icon, title, desc) in zip([col1, col2, col3, col4], features):
    with col:
        st.markdown(f"""
        <div class='ai-card' style='text-align: center; height: 180px;'>
            <div style='font-size: 32px; margin-bottom: 10px;'>{icon}</div>
            <div style='font-size: 15px; font-weight: 700; color: #a78bfa; margin-bottom: 8px;'>{title}</div>
            <div style='font-size: 12px; color: #64748b; line-height: 1.5;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# How it works
st.markdown("## ⚡ How It Works")

steps = [
    ("1", "Upload Resume", "Upload a PDF or DOCX resume. AI extracts name, skills, experience, education, and projects.", "#6C63FF"),
    ("2", "Add Job Description", "Paste or upload the job description. AI extracts required skills, experience, and responsibilities.", "#8b5cf6"),
    ("3", "Run AI Analysis", "Gemini 2.5 Pro + FAISS performs semantic matching across all dimensions.", "#a78bfa"),
    ("4", "Get Insights", "View match scores, skill gaps, strengths, and a full hiring recommendation.", "#60a5fa"),
]

for step in steps:
    num, title, desc, color = step
    st.markdown(f"""
    <div style='display: flex; align-items: flex-start; gap: 20px; margin-bottom: 20px;
                padding: 20px; background: rgba(26,31,46,0.6); border-radius: 12px;
                border-left: 4px solid {color};'>
        <div style='min-width: 40px; height: 40px; border-radius: 50%;
                    background: {color}22; border: 2px solid {color};
                    display: flex; align-items: center; justify-content: center;
                    font-weight: 800; color: {color}; font-size: 16px;'>{num}</div>
        <div>
            <div style='font-weight: 700; color: #e2e8f0; font-size: 15px; margin-bottom: 4px;'>{title}</div>
            <div style='color: #64748b; font-size: 13px;'>{desc}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# CTA
st.markdown("<br>", unsafe_allow_html=True)
st.info("👈 **Use the sidebar** to navigate between pages, or click the links below to get started.")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.page_link("pages/1_📄_Resume_Upload.py", label="📄 Upload Resume", use_container_width=True)
with col_b:
    st.page_link("pages/2_💼_Job_Description.py", label="💼 Add Job Description", use_container_width=True)
with col_c:
    st.page_link("pages/3_🔍_Analysis_Dashboard.py", label="🔍 Run Analysis", use_container_width=True)
