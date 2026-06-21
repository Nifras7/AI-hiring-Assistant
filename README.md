# 🤖 AI Hiring Assistant
## Resume Screening & Job Matching System

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)](https://langchain.com)
[![Gemini](https://img.shields.io/badge/Gemini-2.5_Pro-orange.svg)](https://ai.google.dev)

An AI-powered application that screens resumes against job descriptions using **Gemini 2.5 Pro**, **LangChain**, and **FAISS** semantic search to provide intelligent match scores and hiring recommendations.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Resume Parsing | Extracts text from PDF (pdfplumber + PyPDF2 fallback) and DOCX |
| 🧠 Semantic Matching | FAISS vector search with Gemini embeddings |
| 📊 Weighted Scoring | Skills 40% · Experience 30% · Projects 20% · Education 10% |
| 🤖 AI Analysis | Gemini 2.5 Pro identifies strengths, gaps, and insights |
| 📋 Recruiter Reports | Interview questions, red flags, hiring recommendations |
| ⬇️ Export | Download reports as JSON or PDF |

---

## 🏗️ Architecture

```
User (Browser)
    │
    ▼
Streamlit Multi-Page App (4 pages)
    │
    ├── resume_parser.py  ──►  pdfplumber / PyPDF2 / python-docx
    ├── jd_parser.py      ──►  LangChain + Gemini (structured output)
    │
    ▼
rag_engine.py
    ├── Embedding Service ──►  Gemini gemini-embedding-2
    ├── FAISS Vector Store ──►  Chunked semantic index
    ├── Context Retrieval ──►  Top-K similarity search
    └── Analysis Chain  ──►  Gemini 2.5 Pro → Structured JSON
    │
    ▼
scoring_engine.py     ──►  Weighted score + grade + decision
    │
    ▼
report_generator.py   ──►  JSON / PDF export
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Google API Key with Gemini 2.5 Pro access
  - Get yours at: https://aistudio.google.com/app/apikey

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ai-hiring-assistant.git
cd ai-hiring-assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 🔑 Configuration

### Local Development (`.env`)

```env
GOOGLE_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=models/gemini-embedding-2
```

### Streamlit Cloud (`.streamlit/secrets.toml`)

```toml
GOOGLE_API_KEY = "your_api_key_here"
GEMINI_MODEL = "gemini-2.5-pro"
EMBEDDING_MODEL = "models/gemini-embedding-2"
```

In `config.py`, these defaults are set:
```python
GEMINI_MODEL = "gemini-2.5-pro"
EMBEDDING_MODEL = "models/gemini-embedding-2"
```

---

## 📁 Project Structure

```
ai-hiring-assistant/
│
├── app.py                    # Main entry point (Home page)
├── config.py                 # Centralized configuration
├── prompts.py                # LangChain prompt templates
├── resume_parser.py          # PDF/DOCX text extraction
├── jd_parser.py              # Job description parsing
├── embedding_service.py      # Gemini embeddings wrapper
├── vector_store.py           # FAISS vector store manager
├── rag_engine.py             # RAG pipeline orchestrator
├── scoring_engine.py         # Weighted scoring system
├── report_generator.py       # Report builder (JSON + PDF)
├── utils.py                  # Shared utilities
│
├── pages/
│   ├── 1_📄_Resume_Upload.py
│   ├── 2_💼_Job_Description.py
│   ├── 3_🔍_Analysis_Dashboard.py
│   └── 4_📊_Match_Report.py
│
├── data/
│   ├── uploads/              # Temporary uploaded files
│   ├── vector_db/            # Persisted FAISS indexes
│   └── reports/              # Generated reports
│
├── .streamlit/
│   ├── config.toml           # Streamlit theme
│   └── secrets.toml.example  # Secrets template
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🎯 Scoring System

| Component | Weight | What It Measures |
|---|---|---|
| Skills | **40%** | Technical & soft skill alignment |
| Experience | **30%** | Years, roles, and industry relevance |
| Projects | **20%** | Relevant project work and impact |
| Education | **10%** | Degree, field, and institution match |

**Formula:**
```
Final Score = (Skills × 0.40) + (Experience × 0.30) + (Projects × 0.20) + (Education × 0.10)
```

**Grade Scale:**

| Score | Grade | Decision |
|---|---|---|
| 80–100 | A/A+ | Strong Match ✅ |
| 65–79 | B | Good Match ✅ |
| 50–64 | C | Partial Match ⚠️ |
| 35–49 | D | Weak Match ⚠️ |
| 0–34 | F | Not a Match ❌ |

---

## 🌐 Deployment on Streamlit Cloud

1. **Push to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/yourusername/ai-hiring-assistant.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click **"New app"**
   - Select your GitHub repo and `app.py`
   - Click **"Advanced settings"** → add `GOOGLE_API_KEY` as a secret
   - Click **"Deploy"**

3. **Environment variables on Cloud:**
   - In the app settings → **Secrets**, add:
     ```toml
     GOOGLE_API_KEY = "your_key_here"
     ```

---

## 🔧 GitHub Setup Instructions

```bash
# Initialize repository
git init
git add .
git commit -m "feat: initial AI Hiring Assistant implementation"

# Create GitHub repo at github.com/new, then:
git remote add origin https://github.com/YOUR_USERNAME/ai-hiring-assistant.git
git branch -M main
git push -u origin main
```

**Recommended branch strategy:**
- `main` — production-ready code
- `develop` — active development
- `feature/*` — feature branches

---

## 🛡️ Security Notes

- **Never commit `.env`** or `.streamlit/secrets.toml`
- Both are in `.gitignore` by default
- API keys are read from environment variables only
- File uploads are processed in memory; not permanently stored

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `langchain` + `langchain-google-genai` | LLM orchestration |
| `google-generativeai` | Gemini API access |
| `faiss-cpu` | Vector similarity search |
| `pdfplumber` + `PyPDF2` | PDF text extraction |
| `python-docx` | DOCX text extraction |
| `plotly` | Interactive charts |
| `reportlab` | PDF report generation |
| `pydantic` | Data validation |
| `python-dotenv` | Environment variable loading |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "feat: add my feature"`
4. Push and open a Pull Request

---
## 👨‍💻 Author

**Mohamed Nifras**

Passionate AI Developer | Data Engineer

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ❤️ using Gemini 2.5 Pro, LangChain, and Streamlit*
