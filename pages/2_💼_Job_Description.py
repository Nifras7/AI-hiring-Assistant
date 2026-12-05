"""
Page 2 — Job Description Input
Allows pasting or uploading a JD, then runs structured extraction.
"""
from __future__ import annotations

import html
import streamlit as st
from config import MAX_FILE_SIZE_BYTES
from jd_parser import JDParser
from resume_parser import ResumeParser
from utils import clean_text, ensure_session_state, validate_file

st.set_page_config(page_title="Job Description | AI Hiring Assistant", page_icon="💼", layout="wide")
ensure_session_state()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.ai-card { background: linear-gradient(135deg, #1a1f2e, #1e2438); border: 1px solid rgba(108,99,255,0.2);
           border-radius: 16px; padding: 20px; margin-bottom: 12px; }
.skill-tag { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 12px;
             font-weight: 600; margin: 3px; }
.stButton > button { background: linear-gradient(135deg, #6C63FF, #8B83FF); color: white;
                     border: none; border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom: 24px;'>
    <h1 style='font-size: 28px; font-weight: 800; color: #a78bfa; margin: 0;'>
        💼 Job Description
    </h1>
    <p style='color: #64748b; font-size: 14px; margin-top: 4px;'>
        Paste or upload the job description to extract requirements.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Input Methods
# ─────────────────────────────────────────────────────────────────────────────
tab_paste, tab_upload = st.tabs(["✏️ Paste Text", "📁 Upload File"])

pasted_jd_input = None
uploaded_jd_input = None

with tab_paste:
    st.markdown("#### Paste Job Description")
    pasted_jd_input = st.text_area(
        label="Job Description",
        placeholder="""Paste the full job description here…

Example:
We are looking for a Senior Python Developer with 5+ years of experience in:
• Python, FastAPI, Django
• AWS, Docker, Kubernetes
• PostgreSQL, Redis
• Machine Learning (preferred)
…""",
        height=300,
        key="jd_textarea",
        label_visibility="collapsed",
    )

with tab_upload:
    st.markdown("#### Upload JD File (PDF or DOCX)")
    jd_file = st.file_uploader(
        "Upload JD",
        type=["pdf", "docx", "txt"],
        key="jd_uploader",
        label_visibility="collapsed",
    )

    if jd_file is not None:
        if jd_file.name.lower().endswith(".txt"):
            jd_file.seek(0)
            raw_bytes = jd_file.read()
            if not raw_bytes:
                st.error("❌ Uploaded text file is empty.")
            else:
                uploaded_jd_input = raw_bytes.decode("utf-8", errors="replace")
                st.success(f"✅ Loaded text file: {jd_file.name}")
        else:
            is_valid, err = validate_file(jd_file, MAX_FILE_SIZE_BYTES)
            if not is_valid:
                st.error(f"❌ {err}")
            else:
                with st.spinner("Extracting text from file…"):
                    try:
                        parser = ResumeParser()
                        jd_file.seek(0)
                        uploaded_jd_input = parser.extract_text(jd_file.read(), jd_file.name)
                        st.success(f"✅ Extracted text from {jd_file.name}")
                        preview_val = (
                            uploaded_jd_input[:500] + "…"
                            if len(uploaded_jd_input) > 500
                            else uploaded_jd_input
                        )
                        st.text_area(
                            "Preview",
                            value=preview_val,
                            height=150,
                            disabled=True,
                            key="jd_file_preview",
                        )
                    except Exception as exc:
                        st.error(f"❌ Failed to parse file: {exc}")

jd_text_input = uploaded_jd_input if (uploaded_jd_input and uploaded_jd_input.strip()) else pasted_jd_input

# ─────────────────────────────────────────────────────────────────────────────
# Extract & Analyze JD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")

col_btn, col_status = st.columns([1, 2])

with col_btn:
    extract_clicked = st.button(
        "⚡ Extract JD Requirements",
        use_container_width=True,
        type="primary",
        disabled=not bool(jd_text_input and jd_text_input.strip()),
    )

if extract_clicked and jd_text_input and jd_text_input.strip():
    cleaned_jd = clean_text(jd_text_input)

    with st.spinner("🤖 AI is analyzing the job description…"):
        try:
            from config import GOOGLE_API_KEY, GEMINI_MODEL, LLM_TEMPERATURE, LLM_TIMEOUT, LLM_MAX_TOKENS
            from langchain_google_genai import ChatGoogleGenerativeAI

            if not GOOGLE_API_KEY:
                raise ValueError(
                    "GOOGLE_API_KEY is missing. Set it in .env or Streamlit secrets."
                )

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=LLM_TEMPERATURE,
                max_output_tokens=LLM_MAX_TOKENS,
                timeout=LLM_TIMEOUT,
            )
            parser_jd = JDParser(llm)
            jd_parsed = parser_jd.parse(cleaned_jd)

            st.session_state["jd_text"] = cleaned_jd
            st.session_state["jd_parsed"] = jd_parsed
            st.session_state["analysis_done"] = False
            st.session_state["analysis_result"] = None
            st.session_state["match_score"] = None
            st.session_state["report"] = None

            st.success("✅ Job description analyzed successfully!")
            st.rerun()

        except Exception as exc:
            st.error(f"❌ Extraction failed: {exc}")
            # Still save the raw text for fallback
            st.session_state["jd_text"] = cleaned_jd
            st.session_state["jd_parsed"] = None

# Show textarea for raw JD (always allow saving raw text without LLM)
if jd_text_input and jd_text_input.strip() and not extract_clicked:
    if st.button("💾 Save Raw JD (Skip AI Extraction)", use_container_width=False):
        st.session_state["jd_text"] = clean_text(jd_text_input)
        st.session_state["jd_parsed"] = None
        st.session_state["analysis_done"] = False
        st.session_state["analysis_result"] = None
        st.session_state["match_score"] = None
        st.session_state["report"] = None
        st.success("✅ JD saved. Note: AI extraction skipped — matching will still work via raw text.")
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Display Parsed JD
# ─────────────────────────────────────────────────────────────────────────────
jd_parsed = st.session_state.get("jd_parsed")

if jd_parsed:
    st.markdown("---")
    st.markdown("## 📋 Extracted Job Requirements")

    col_info, col_skills = st.columns([1, 1], gap="large")

    with col_info:
        exp_val = jd_parsed.required_experience_years
        exp_display = f"{exp_val} years" if exp_val is not None else "Not specified"
        st.markdown(f"""
        <div class='ai-card'>
            <div style='font-size: 18px; font-weight: 700; color: #a78bfa; margin-bottom: 12px;'>
                {html.escape(jd_parsed.job_title)}
            </div>
            <div style='font-size: 13px; color: #94a3b8; line-height: 2;'>
                🏢 <b>Company:</b> {html.escape(jd_parsed.company or "Not specified")}<br>
                📍 <b>Location:</b> {html.escape(jd_parsed.location or "Not specified")}<br>
                💼 <b>Type:</b> {html.escape(jd_parsed.employment_type or "Not specified")}<br>
                📅 <b>Experience:</b> {html.escape(exp_display)}<br>
                🎓 <b>Education:</b> {html.escape(jd_parsed.required_education or "Not specified")}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if jd_parsed.responsibilities:
            st.markdown("#### 📌 Responsibilities")
            for resp in jd_parsed.responsibilities[:6]:
                st.markdown(f"- {resp}")

    with col_skills:
        if jd_parsed.required_skills:
            st.markdown("#### ✅ Required Skills")
            tags = " ".join([
                f"<span class='skill-tag' style='background: rgba(108,99,255,0.2); color: #a78bfa; "
                f"border: 1px solid rgba(108,99,255,0.4);'>{html.escape(s)}</span>"
                for s in jd_parsed.required_skills
            ])
            st.markdown(tags, unsafe_allow_html=True)

        if jd_parsed.preferred_skills:
            st.markdown("#### ⭐ Preferred Skills")
            tags = " ".join([
                f"<span class='skill-tag' style='background: rgba(96,165,250,0.1); color: #60a5fa; "
                f"border: 1px solid rgba(96,165,250,0.3);'>{html.escape(s)}</span>"
                for s in jd_parsed.preferred_skills
            ])
            st.markdown(tags, unsafe_allow_html=True)

        if jd_parsed.keywords:
            st.markdown("#### 🔑 Key Keywords")
            tags = " ".join([
                f"<span class='skill-tag' style='background: rgba(234,179,8,0.1); color: #eab308; "
                f"border: 1px solid rgba(234,179,8,0.3);'>{html.escape(k)}</span>"
                for k in jd_parsed.keywords[:15]
            ])
            st.markdown(tags, unsafe_allow_html=True)

elif st.session_state.get("jd_text"):
    st.markdown("---")
    st.info("ℹ️ Job description saved (raw text only). AI extraction was skipped — the analysis engine will still process it.")

# ─────────────────────────────────────────────────────────────────────────────
# Next Step
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.get("jd_text") and st.session_state.get("resume_text"):
    st.markdown("---")
    st.success("✅ Both resume and JD are ready! Proceed to the Analysis Dashboard.")
    st.page_link("pages/3_🔍_Analysis_Dashboard.py", label="🔍 Run AI Analysis →", use_container_width=False)
elif st.session_state.get("jd_text"):
    st.markdown("---")
    st.warning("⚠️ Job description saved, but no resume uploaded yet.")
    st.page_link("pages/1_📄_Resume_Upload.py", label="📄 Upload Resume first →", use_container_width=False)
