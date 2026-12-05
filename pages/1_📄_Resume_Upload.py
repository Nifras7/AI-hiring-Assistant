"""
Page 1 — Resume Upload
Handles file upload, text extraction, and preview.
"""
from __future__ import annotations

import html
import streamlit as st
from config import MAX_FILE_SIZE_BYTES
from resume_parser import ResumeParser
from utils import clean_text, ensure_session_state, get_file_extension, validate_file

st.set_page_config(page_title="Upload Resume | AI Hiring Assistant", page_icon="📄", layout="wide")
ensure_session_state()

# Inject shared CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.ai-card { background: linear-gradient(135deg, #1a1f2e, #1e2438); border: 1px solid rgba(108,99,255,0.2);
           border-radius: 16px; padding: 24px; margin-bottom: 16px; }
.stButton > button { background: linear-gradient(135deg, #6C63FF, #8B83FF); color: white;
                     border: none; border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom: 24px;'>
    <h1 style='font-size: 28px; font-weight: 800; color: #a78bfa; margin: 0;'>
        📄 Resume Upload
    </h1>
    <p style='color: #64748b; font-size: 14px; margin-top: 4px;'>
        Upload a candidate's resume in PDF or DOCX format.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Layout: Uploader | Preview
# ─────────────────────────────────────────────────────────────────────────────
col_upload, col_preview = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📁 Select File")

    uploaded_file = st.file_uploader(
        label="Drop your resume here",
        type=["pdf", "docx"],
        help="Supported formats: PDF, DOCX. Max 10 MB.",
        key="resume_uploader",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # Validate
        is_valid, error_msg = validate_file(uploaded_file, MAX_FILE_SIZE_BYTES)

        if not is_valid:
            st.error(f"❌ {error_msg}")
        else:
            ext = get_file_extension(uploaded_file.name)
            file_size_kb = uploaded_file.size / 1024
            safe_filename = html.escape(uploaded_file.name)

            # File info card
            st.markdown(f"""
            <div class='ai-card'>
                <div style='font-size: 13px; color: #94a3b8; margin-bottom: 8px;'>File Details</div>
                <div style='display: flex; gap: 24px;'>
                    <div>
                        <div style='font-size: 11px; color: #64748b;'>NAME</div>
                        <div style='font-weight: 600; color: #e2e8f0; font-size: 13px;'>{safe_filename}</div>
                    </div>
                    <div>
                        <div style='font-size: 11px; color: #64748b;'>TYPE</div>
                        <div style='font-weight: 600; color: #a78bfa; font-size: 13px; text-transform: uppercase;'>{html.escape(ext)}</div>
                    </div>
                    <div>
                        <div style='font-size: 11px; color: #64748b;'>SIZE</div>
                        <div style='font-weight: 600; color: #e2e8f0; font-size: 13px;'>{file_size_kb:.1f} KB</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Parse button
            if st.button("⚡ Extract Text from Resume", use_container_width=True, type="primary"):
                with st.spinner("🔍 Parsing resume…"):
                    try:
                        parser = ResumeParser()
                        uploaded_file.seek(0)
                        file_bytes = uploaded_file.read()
                        raw_text = parser.extract_text(file_bytes, uploaded_file.name)
                        cleaned = clean_text(raw_text)

                        if len(cleaned) < 50:
                            st.error("❌ Could not extract meaningful text from this file. The PDF may be image-based. Please try a text-based PDF or DOCX.")
                        else:
                            st.session_state["resume_text"] = cleaned
                            st.session_state["resume_filename"] = uploaded_file.name
                            # Reset downstream state
                            st.session_state["analysis_done"] = False
                            st.session_state["analysis_result"] = None
                            st.session_state["match_score"] = None
                            st.session_state["report"] = None
                            st.success(f"✅ Successfully extracted {len(cleaned):,} characters!")
                            st.rerun()

                    except Exception as exc:
                        st.error(f"❌ Parsing failed: {exc}")

    # Show status if already loaded
    if st.session_state.get("resume_text"):
        st.markdown("---")
        fname = st.session_state.get("resume_filename", "Unknown")
        chars = len(st.session_state["resume_text"])
        st.success(f"✅ **{fname}** loaded — {chars:,} characters extracted")

        if st.button("🗑️ Clear Resume", use_container_width=True):
            st.session_state["resume_text"] = None
            st.session_state["resume_filename"] = None
            st.session_state["analysis_done"] = False
            st.session_state["analysis_result"] = None
            st.session_state["match_score"] = None
            st.session_state["report"] = None
            st.rerun()

    # Tips
    st.markdown("---")
    st.markdown("### 💡 Tips for Best Results")
    tips = [
        "Use **text-based PDFs** — scanned image PDFs may not parse correctly",
        "DOCX files with proper headings give the most structured extraction",
        "Include **all sections**: skills, experience, education, projects, certifications",
        "Avoid password-protected files",
    ]
    for tip in tips:
        st.markdown(f"- {tip}")


with col_preview:
    st.markdown("### 👁️ Extracted Text Preview")

    resume_text = st.session_state.get("resume_text")

    if resume_text:
        # Stats row
        word_count = len(resume_text.split())
        char_count = len(resume_text)
        line_count = resume_text.count("\n")

        m1, m2, m3 = st.columns(3)
        m1.metric("Characters", f"{char_count:,}")
        m2.metric("Words", f"{word_count:,}")
        m3.metric("Lines", f"{line_count:,}")

        st.markdown("---")
        st.text_area(
            label="Extracted Content",
            value=resume_text,
            height=450,
            disabled=True,
            key="resume_preview",
            label_visibility="collapsed",
        )
    else:
        st.markdown("""
        <div class='ai-card' style='text-align: center; padding: 60px 24px;'>
            <div style='font-size: 48px; margin-bottom: 16px;'>📂</div>
            <div style='font-size: 15px; font-weight: 600; color: #64748b;'>
                Upload a resume to see the extracted text here
            </div>
            <div style='font-size: 12px; color: #475569; margin-top: 8px;'>
                Supports PDF and DOCX formats
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Next Step CTA
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.get("resume_text"):
    st.markdown("---")
    st.markdown("### ➡️ Next Step")
    st.info("Resume uploaded! Now add the job description to continue.")
    st.page_link("pages/2_💼_Job_Description.py", label="💼 Go to Job Description →", use_container_width=False)
