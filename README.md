# EduPilot AI

**Intelligent Academic Support. Powered by Evidence.**

> **Portfolio & Demonstration Notice:** EduPilot AI is an end-to-end portfolio and demonstration platform built to illustrate how Retrieval-Augmented Generation (RAG), formative assessment tooling, institutional query analytics, and Responsible AI guardrails can support university operations. It is **not** an officially deployed university system, has **not** been adopted by a university, and makes **no** claims of measured real-world student outcome improvements.

---

## 1. Project Overview

**EduPilot AI** is a full-stack Python & Streamlit AI education support platform demonstrating document-grounded student assistance, formative rubric-based feedback, and privacy-preserving institutional analytics over synthetic university policies (*Northbridge Metropolitan University*).

### Key Features
- **AI Study Assistant**: Multi-mode conversational assistant (*Simple Explanation*, *Detailed Learning*, *Exam Preparation*) with session memory, inline `[Document, p. X]` citations, expandable source passages with cosine similarity transparency, helpful/unhelpful feedback buttons, and deterministic **Insufficient Evidence Fallbacks**.
- **University Knowledge Hub & RAG Engine**: PDF, DOCX, TXT, and Markdown ingestion with extension/size validation, SHA-256 deduplication, page-preserving sliding-window chunking (`800` / `120` tokens), local Sentence Transformer embeddings (`all-MiniLM-L6-v2`), persistent ChromaDB cosine indexing, document reprocessing/deletion, and an integrated **32-case RAG Evaluation Suite**.
- **Assessment Feedback Assistant**: Criterion-wise formative draft evaluation against supplied instructions and rubrics—prohibiting grade prediction, rubric fabrication, and automated assignment writing.
- **Faculty Insights Dashboard**: Privacy-preserving Plotly analytics (6 interactive charts, date/category filters, synthetic-data toggle, aggregated CSV export) surfacing recurring topics and unsupported-query gaps without exposing student identities or raw conversations.
- **Responsible AI & Provider Settings**: Environment-only API key protection, live error isolation (no silent Demo Mode fallback on live provider errors), configurable Google Gemini (`google-genai`) & OpenAI (`openai`) providers, and clearly labelled **Demo Mode** when no API key is set.

---

## 2. Business Problem

Universities maintain thousands of pages of academic integrity policies, assessment guidelines, and student support handbooks across fragmented PDFs and portals. Students struggle to find authoritative answers quickly, faculty spend considerable time triaging repetitive procedural questions, and generic ungrounded AI chatbots risk fabricating institutional deadlines, penalties, or appeal rights.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & Visualisation** | Python 3.13, Streamlit (`1.67.0`), Custom CSS, Plotly (`7.2.0`), Pandas (`3.1.1`) |
| **LLM Providers** | Google Gemini (`google-genai==3.6.1`), OpenAI (`openai==3.60.0`), Demo Mode fallback |
| **Vector Store & Embeddings** | ChromaDB (`1.5.9`, cosine HNSW), Sentence Transformers (`6.3.0`, `all-MiniLM-L6-v2`) |
| **Document Parsing** | PyMuPDF (`2.2`), `python-docx` (`1.2.0`), ReportLab (`5.1.2`), UTF-8/fallback text & Markdown |
| **Database & Config** | SQLite (`documents`, `query_logs`, `feedback`, `evaluation_results`, `governance_settings`), `python-dotenv` (`1.2.4`) |
| **Testing** | `pytest` (`9.2.0`) — 23 automated unit, integration, RAG regression, and security tests |

---

## 4. Architecture Diagram

```mermaid
flowchart LR
    U[User / Streamlit UI] --> NAV[Sidebar & 7 Page Modules]
    NAV --> CHAT[AI Study Assistant]
    NAV --> HUB[University Knowledge Hub]
    NAV --> ASSESS[Assessment Feedback]
    NAV --> INSIGHTS[Faculty Insights]

    HUB --> DP[Document Processor<br/>PyMuPDF / python-docx]
    DP --> EMB[Embedding Service<br/>Sentence Transformers]
    EMB --> VDB[(ChromaDB<br/>Cosine Vector Store)]
    DP --> SQL[(SQLite Database<br/>Metadata / Logs / Feedback)]

    CHAT --> RAG[RAG Service<br/>Intent + Hybrid Gate]
    RAG --> EMB
    RAG --> VDB
    RAG --> LLM[LLM Service<br/>Gemini / OpenAI / Demo Mode]
    CHAT --> SQL

    ASSESS --> LLM
    INSIGHTS --> SQL
    HUB --> EVAL[RAG Evaluation Service<br/>32 Benchmark Cases]
    EVAL --> RAG
    EVAL --> SQL
```

---

## 5. RAG Workflow

```mermaid
flowchart TD
    Q[Student Question + Mode] --> CLF[Classify Intent & Institutional Requirement]
    CLF --> EMB[Generate 384-dim Query Embedding]
    EMB --> RET[ChromaDB Cosine Search + Hybrid Rerank]
    RET --> GATE[Relevance Gate:<br/>1. cosine_sim >= 0.32<br/>2. Explicit unit code check e.g. BUS301<br/>3. Lexical overlap & specificity anchor]
    GATE -->|Institutional & 0 chunks passed| FB[Insufficient-Evidence Fallback<br/>No LLM guess]
    GATE -->|Evidence passed| PRM[Wrap in untrusted &lt;evidence&gt; tags<br/>Enforce Document + Page citations]
    GATE -->|General concept| GEN[General Academic Explanation Mode]
    PRM --> LLM[Gemini / OpenAI / Demo Mode Preview]
    GEN --> LLM
```

1. **Ingestion:** Files are validated, SHA-256 deduplicated, parsed page-by-page, split into overlapping chunks, embedded via `all-MiniLM-L6-v2`, and persisted in ChromaDB + SQLite.
2. **Threshold & Sufficiency Gating:** Institution-specific queries must pass cosine similarity (`>= 0.32`), explicit course/unit code matching, and high-specificity term overlap checks before reaching the LLM.
3. **Untrusted Context Isolation:** Retrieved passages are placed inside `<evidence>` tags and treated strictly as passive data to mitigate indirect prompt injection.

---

## 6. Installation Instructions

```bash
# 1. Clone and enter the repository
git clone https://github.com/Manish-Garg2/EduPilot-AI.git
cd EduPilot-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

---

## 7. Gemini API Configuration

EduPilot AI reads API keys **exclusively** from environment variables or a local `.env` file (never stored in SQLite or printed in logs/UI).

```bash
cp .env.example .env
```

Edit `.env`:
```ini
EDUPILOT_LLM_PROVIDER=gemini
GEMINI_API_KEY=your_actual_gemini_api_key
EDUPILOT_GEMINI_MODEL=gemini-3.5-flash-lite
```

> **Model Availability Note:** `gemini-3.8-flash` is configured as the default in `config/settings.py` and `.env.example` (replacing retired `gemini-2.5-flash`). During verification, `gemini-3.8-flash` returned temporary `503 UNAVAILABLE` high-demand errors, while `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` succeeded live.  
> **Demo Mode:** If no API key is configured, the platform starts cleanly in clearly labelled **Demo Mode** (running local embeddings, ChromaDB retrieval, SQLite analytics, and extractive evidence previews without pretending to call a live LLM).

---

## 8. Application Launch Instructions

```bash
streamlit run app.py
```

To load the three fictional *Northbridge Metropolitan University* demonstration PDFs (`data/sample_data/`):
- Open **University Knowledge Hub** → **Document Library & Ingestion** → click **Load Sample Knowledge Base**.

---

## 9. Testing & Evaluation Instructions

Run the complete automated test suite (`23 passed` verified):
```bash
pytest -v
```

Run the 32-case RAG Evaluation Suite directly from **University Knowledge Hub** → **RAG Evaluation Suite** ([`evaluation/test_cases.json`](evaluation/test_cases.json)). The committed [`evaluation/evaluation_results.csv`](evaluation/evaluation_results.csv) file is **synthetic Demo Mode benchmark output** (`run_id: eval-23018769`), testing retrieval and fallback logic against the three fictional sample PDFs without live LLM calls.

### Verified Benchmark Summary (`eval-23018769` — Synthetic Demo Mode)
- **Retrieval Pass Rate:** `96.9%` (`31 / 32`)
- **Unsupported-Question Handling:** `100.0%` (`5 / 5`)
- **Citation Correctness:** `92.6%` (`25 / 27` supported cases)
- **Context Coverage:** `93.2%` overall (`92.0%` supported cases)
- **Human-Reviewed Groundedness:** *Not Conducted (Requires Human Review)*

---

## 10. Responsible AI Limitations

- **Demonstration Scope Only:** Not deployed in a live university environment and makes no claims of measured institutional impact.
- **Human Review Pending:** Automated metrics measure retrieval, keyword coverage, citation presence, and refusal behavior; formal human-reviewed groundedness scoring has not yet been conducted.
- **Similarity ≠ Factual Confidence:** Cosine similarity scores measure embedding proximity only and do not guarantee factual accuracy.
- **OpenAI Untested Live:** OpenAI provider abstraction is implemented via `openai==3.60.0` but has not been live-tested against OpenAI endpoints.
- **Single-Node Storage & OCR:** Local SQLite + ChromaDB is intended for demonstration scale, and scanned image-only PDFs require OCR preprocessing before ingestion.

---

## 11. Portfolio Documentation & Screenshots

- **Cloud Deployment Guide:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- **Technical Case Study:** [`docs/EDUPILOT_CASE_STUDY.md`](docs/EDUPILOT_CASE_STUDY.md)
- **Interview Preparation Guide:** [`docs/INTERVIEW_PREPARATION.md`](docs/INTERVIEW_PREPARATION.md)
- **Application Screenshots:** [`screenshots/`](screenshots/)
  - [`01_overview_dashboard.png`](screenshots/01_overview_dashboard.png) — Overview Dashboard
  - [`02_ai_study_assistant_gemini.png`](screenshots/02_ai_study_assistant_gemini.png) — AI Study Assistant (Live Gemini `gemini-3.5-flash-lite` Response)
  - [`03_university_knowledge_hub.png`](screenshots/03_university_knowledge_hub.png) — University Knowledge Hub
  - [`04_retrieved_evidence_citations.png`](screenshots/04_retrieved_evidence_citations.png) — Expanded Retrieved Evidence & Page Citations
  - [`05_assessment_feedback.png`](screenshots/05_assessment_feedback.png) — Formative Assessment Feedback Assistant
  - [`06_faculty_insights.png`](screenshots/06_faculty_insights.png) — Faculty Insights Plotly Analytics
  - [`07_responsible_ai.png`](screenshots/07_responsible_ai.png) — Responsible AI & Governance
