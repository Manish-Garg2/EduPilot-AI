# EduPilot AI — Technical Case Study & Portfolio Architecture

**Subtitle:** Intelligent Academic Support. Powered by Evidence.  
**Target Audience:** Deloitte Technology & Transformation – Education Practice (AI in Education)  
**Document Type:** Portfolio & Technical Architecture Case Study (Demonstration Platform)

> **Scope & Accuracy Notice:** EduPilot AI is a standalone portfolio and demonstration platform built using fictional institutional policies (*Northbridge Metropolitan University*). It is **not** a production university deployment, has **not** been adopted by an educational institution, and makes **no** claims of measured student outcome improvements or commercial impact. All test results, benchmark metrics, and live API observations reported below are strictly distinguished by source (automated tests, synthetic Demo Mode benchmark, live Gemini API verification, and unconducted human review).

---

## 1. Executive Summary

Higher-education institutions manage thousands of pages of academic integrity policies, assessment guidelines, course handbooks, and student support procedures. Students struggle to locate authoritative answers quickly, while faculty and academic advisors repeatedly triage routine policy inquiries. Conversely, deploying ungrounded general-purpose chatbots introduces unacceptable hallucination risks—inventing deadlines, penalty percentages, or appeal rights.

**EduPilot AI** demonstrates an end-to-end, evidence-grounded academic support platform built in Python and Streamlit. It combines:
- A threshold-gated, hybrid lexical-semantic **Retrieval-Augmented Generation (RAG)** pipeline over **ChromaDB** and **Sentence Transformers** (`all-MiniLM-L6-v2`) with page-level citations.
- A provider-agnostic **LLM abstraction layer** supporting Google Gemini (`google-genai==3.6.1`) and OpenAI (`openai==3.60.0`), plus a clearly labelled **Demo Mode** when credentials are absent.
- A **Formative Assessment Feedback Assistant** designed around academic integrity guardrails (no grade prediction, no rubric fabrication, no automated assignment writing).
- A privacy-preserving **Faculty Insights** dashboard built on **SQLite** and **Plotly** that surfaces recurring student support themes and unsupported-query gaps without exposing student identities or raw private chats.

In verification, all **23 automated `pytest` tests** passed (`37.88s`), the **32-case synthetic RAG benchmark** (`run_id: eval-23018769`, executed in Demo Mode) achieved **96.9% retrieval pass rate** and **100.0% unsupported-question handling**, and live Gemini integration succeeded with **`gemini-3.5-flash-lite`** across **10 indexed vectors** from the three synthetic university PDFs.

---

## 2. Business Problem and Opportunity

### Operational Challenges in Higher Education
1. **Policy Fragmentation:** Academic regulations, unit outlines, rubric rules, and wellbeing/accessibility procedures reside across separate PDFs and portals.
2. **High-Friction Routine Triage:** Faculty coordinators and student services teams spend substantial time answering repetitive procedural questions (e.g., late penalties, short extension windows, referencing defaults).
3. **Hallucination & Compliance Risk in Generic LLMs:** Standard conversational AI tools answer institutional policy questions from parametric memory, fabricating non-existent rules or citing incorrect deadlines.
4. **Blind Spots in Curriculum & Support Clarity:** Without structured telemetry, institutions lack visibility into which policy areas generate confusion or lack documentation.

### Transformation Opportunity
An evidence-grounded AI layer demonstrates how universities could:
- Deliver **24/7 citation-backed guidance** tied strictly to approved institutional documents.
- Enforce deterministic **insufficient-evidence fallbacks** when documentation is missing or out of scope.
- Provide **formative draft self-check feedback** that reinforces learning rather than bypassing assessment integrity.
- Surface **anonymised, aggregated demand signals** to help academic leaders refine handbooks and student FAQs.

---

## 3. Target Users and Stakeholder Requirements

| Persona | Core Needs | Key System Guarantees |
| :--- | :--- | :--- |
| **University Students** | Plain-language concept explanations, verifiable policy/deadline answers, exam revision support, formative draft feedback | 3 response modes (*Simple Explanation*, *Detailed Learning*, *Exam Preparation*); inline `[Document, p. X]` citations; explicit insufficient-evidence notices |
| **Faculty & Educators** | Reduced repetitive policy queries; visibility into recurring student confusion areas; preservation of academic integrity | Aggregated topic & unsupported-query analytics; formative-only rubric feedback (never assigns marks or writes submissions) |
| **Academic Administrators** | Safe document lifecycle management; configurable retrieval thresholds; transparent Responsible AI governance | SHA-256 deduplication; vector reprocessing & deletion; environment-only secret management; configurable governance controls |

---

## 4. Product Overview and Functional Modules

EduPilot AI is structured around seven Streamlit navigation views backed by modular backend services:

1. **Overview ([`render_overview`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/dashboard.py#L14-L163)):** KPI cards (indexed documents, live vs. synthetic demo queries, active isolated sessions, helpful feedback rate), quick module navigation, and recent activity.
2. **AI Study Assistant ([`render_chat_interface`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/chat_interface.py#L20-L224)):** Multi-mode conversational assistant with session memory, 6 suggested prompts, copyable markdown responses, helpful/unhelpful feedback buttons, and expandable **Retrieved Evidence Sources** showing cosine similarity scores.
3. **University Knowledge Hub ([`render_knowledge_hub`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/knowledge_hub.py#L15-L216)):** Three-tab workbench featuring (a) Document Library & Ingestion (PDF/DOCX/TXT/MD upload + one-click sample PDF loader + search/reprocess/delete), (b) 32-case RAG Evaluation Suite with CSV export, and (c) Retrieval Inspector.
4. **Assessment Feedback ([`render_assessment_feedback`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/assessment_feedback.py#L36-L115)):** Criterion-wise formative draft evaluation against supplied instructions and rubric criteria with downloadable Markdown feedback reports.
5. **Faculty Insights ([`render_faculty_insights`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/dashboard.py#L166-L273)):** Six interactive Plotly charts with date/category filters, synthetic-data toggle, unsupported-query theme breakdown, and anonymised CSV export.
6. **Responsible AI ([`render_responsible_ai`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/governance_and_settings.py#L64-L182)):** Eight Responsible AI principles, technical safeguards summary, institutional disclaimer, and persisted governance settings.
7. **Settings ([`render_settings`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/components/governance_and_settings.py#L185-L337)):** Provider/model selection, RAG parameter tuning (`top_k`, `chunk_size`, `chunk_overlap`, `relevance_threshold`, `temperature`), live provider connection test button, and SQLite/ChromaDB diagnostics.

---

## 5. Technical Architecture

EduPilot AI separates presentation (`components/`), orchestration & domain logic (`services/`), configuration (`config/`), and persistence (`database/`, `data/`):

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (Streamlit + Custom CSS + Plotly)"]
        NAV[Sidebar Navigation & Session State]
        OV[Overview]
        CHAT[AI Study Assistant]
        HUB[University Knowledge Hub & Eval UI]
        AF[Assessment Feedback]
        FI[Faculty Insights]
        RAI[Responsible AI & Settings]
        NAV --> OV & CHAT & HUB & AF & FI & RAI
    end

    subgraph SVC["Service Layer (Python Backend)"]
        DP[DocumentProcessor<br/>Validation · Extraction · Chunking]
        EMB[EmbeddingService<br/>all-MiniLM-L6-v2]
        RAG[RAGService<br/>Intent Classifier · Hybrid Gate · Grounding]
        LLM[LLMService<br/>Provider Abstraction · Error Redaction]
        ASSESS[AssessmentService<br/>Formative Rubric Review]
        EVAL[EvaluationService<br/>32-Case Benchmark Runner]
        ANA[AnalyticsService & FeedbackService]
    end

    subgraph DATA["Persistence & External Providers"]
        CHROMA[(ChromaDB<br/>Cosine HNSW Vector Store)]
        SQL[(SQLite<br/>documents · query_logs · feedback<br/>evaluation_results · governance_settings)]
        FS[(Local File Store<br/>data/uploads · data/sample_data)]
        GEM[Google Gemini API<br/>google-genai SDK]
        OAI[OpenAI API<br/>openai SDK]
    end

    HUB --> DP & EVAL
    DP --> FS & EMB & CHROMA & SQL
    CHAT --> RAG & ANA
    RAG --> EMB & CHROMA & LLM & SQL
    AF --> ASSESS --> LLM
    FI --> ANA --> SQL
    EVAL --> RAG & SQL
    LLM --> GEM & OAI
```

### Technology Stack Table

| Layer | Component / Library | Pinned Version | Role in Architecture |
| :--- | :--- | :--- | :--- |
| **UI & Visualisation** | `streamlit`, `plotly`, `pandas` | `1.67.0`, `7.2.0`, `3.1.1` | Multi-page SaaS interface, session state isolation, interactive charts |
| **Primary LLM SDK** | `google-genai` | `3.6.1` | Official Google Gemini SDK (`genai.Client`, `models.generate_content`) |
| **Alternative LLM SDK** | `openai` | `3.60.0` | Configurable alternative LLM provider abstraction |
| **Vector Store** | `chromadb` | `1.5.9` | Persistent local HNSW cosine similarity index (`data/chroma_db`) |
| **Embeddings** | `sentence-transformers` | `6.3.0` | Local L2-normalised 384-dim embeddings (`all-MiniLM-L6-v2`) |
| **Document Parsing** | `pymupdf`, `python-docx`, `reportlab` | `2.2`, `1.2.0`, `5.1.2` | PDF/DOCX extraction and deterministic synthetic sample PDF generation |
| **Relational Data & Config** | `sqlite3` (stdlib), `python-dotenv` | stdlib, `1.2.4` | Metadata, anonymised telemetry, feedback, evaluation logs, `.env` loading |
| **Automated Testing** | `pytest` | `9.2.0` | Unit, integration, RAG regression, and security test suite |

---

## 6. Detailed RAG Workflow

```mermaid
flowchart TD
    Q[Student Query + Response Mode] --> CLF["RAGService.classify_query()<br/>Category · Topic · Institutional Evidence Flag"]
    CLF --> EMB["EmbeddingService.embed_query()<br/>384-dim L2-normalised vector"]
    EMB --> VEC["ChromaDB Candidate Search<br/>candidate_k = max(top_k * 3, 12)"]
    VEC --> GATE["Hybrid Relevance & Sufficiency Gate<br/>1. cosine_sim >= 0.32<br/>2. Explicit unit code match (e.g., BUS301)<br/>3. Lexical overlap >= 0.30 (if sim < 0.62)<br/>4. High-specificity term >= 1 (if sim < 0.55)"]

    GATE --> CHECK{"Institutional Query AND<br/>0 Chunks Passed?"}
    CHECK -- Yes --> FALLBACK["Deterministic Insufficient-Evidence Fallback<br/>Zero LLM hallucination · Logs 'insufficient_evidence'"]
    CHECK -- No --> MODE{"Chunks Passed > 0?"}
    MODE -- Yes --> PROMPT["Wrap passages in untrusted &lt;evidence&gt; tags<br/>Enforce inline [Document, p. X] citations"]
    MODE -- No --> GENEXP["General Academic Explanation Mode<br/>Explicitly notes no institutional docs used"]

    PROMPT --> LLM["LLMService.generate()<br/>Gemini / OpenAI / Demo Mode Preview"]
    GENEXP --> LLM
    LLM --> OUT["Return RAGResponse + Sources + Telemetry Log"]
```

### Key Architectural Decisions in Retrieval
1. **Intent-Aware Gating:** [`RAGService.classify_query`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/rag_service.py#L118-L150) uses word-boundary matching against institutional keywords to distinguish policy/campus questions (which require document evidence) from general conceptual questions (e.g., *"Explain Bayes' theorem"*).
2. **Candidate Expansion + Hybrid Reranking:** Fetching `max(top_k * 3, 12)` candidates and ranking by `0.72 * cosine_sim + 0.28 * lexical_overlap` prevents important page-specific matches from being displaced by longer generic sections, while preserving raw `cosine_sim` for threshold checks and UI transparency.
3. **Explicit Code & High-Specificity Guards:** Prevents generic academic words (`final`, `exam`, `scheduled`) from falsely triggering retrieval on out-of-scope queries (such as specific unit codes not present in the knowledge base).

---

## 7. Gemini API Integration

[`LLMService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/llm_service.py#L28-L202) decouples prompt orchestration from vendor SDKs:
- **Official SDK Implementation:** Uses `from google import genai` and `from google.genai import types` (`google-genai==3.6.1`), instantiating `genai.Client(api_key=api_key)` and calling `client.models.generate_content(...)` with `types.GenerateContentConfig(system_instruction=..., temperature=..., max_output_tokens=...)` and multi-turn `types.Content` history (`user`/`model` roles).
- **Model Configuration & Availability Findings:**
  - Default in [`config/settings.py`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/config/settings.py#L21) and [`.env.example`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/.env.example#L17): `gemini-3.8-flash` (the official replacement recommended when Google retired `gemini-2.5-flash` with `404 NOT_FOUND` for new users).
  - During the live verification window, `gemini-3.8-flash` returned `503 UNAVAILABLE` (*"currently experiencing high demand"*). Switching `EDUPILOT_GEMINI_MODEL=gemini-3.5-flash-lite` in `.env` verified that `.env` configuration overrides are respected and enabled clean live verification.
  - Whitelisted models in `SUPPORTED_MODELS["gemini"]`: `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash`.
- **Fail-Loud Live Errors & Secret Protection:** Live provider exceptions are sanitised via regex redaction (`AIza...`, `sk-...`, `key=...`) and return `is_demo_mode=False` with an explicit `Live API Error` state—never silently falling back to Demo Mode.
- **OpenAI Status:** `OpenAIProvider` (`openai==3.60.0`) is implemented behind the same `generate()` interface, but **has not been live-tested** against OpenAI's API.

### Observed Live Gemini Integration Metrics (`gemini-3.5-flash-lite`)

| Verification Step | Outcome | Observed Latency | Details |
| :--- | :--- | :--- | :--- |
| **`LLMService.test_connection()`** | Passed (`True`) | `2.2764 s` | Confirmed live connectivity via `.env` |
| **Direct Prompt Generation** | Passed (`is_demo_mode=False`) | `1.6427 s` | Genuine 2-sentence RAG explanation returned |
| **Document-Grounded RAG Query** | Passed (`supported`) | `3.6088 s` | Retrieved `sample_academic_policy.pdf p.2` (`cosine_sim=0.6369`); generated cited answer (`[sample_academic_policy.pdf, p. 2]`) |
| **Unsupported `BUS301` Query** | Passed (`insufficient_evidence`) | `0.0558 s` | Blocked at retrieval gate (`0` chunks passed; `top_sim=0.3662`); no hallucinated answer |

---

## 8. Document Processing and Embedding Generation

Implemented in [`DocumentProcessor`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/document_processor.py#L75-L343) and [`EmbeddingService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/embedding_service.py#L10-L43):
1. **Upload Security & Validation:** Whitelist check (`.pdf`, `.docx`, `.txt`, `.md`), `20 MB` default cap, non-empty check, and filename sanitisation (`Path.name` + character filtering) to prevent path traversal.
2. **SHA-256 Deduplication:** Computes `sha256` over raw bytes and checks SQLite `documents.file_hash` prior to saving or embedding. Sample PDFs use ReportLab `invariant=1` for deterministic hashes across reloads.
3. **Page-Preserving Extraction:** PyMuPDF (`pymupdf.open`) extracts text page-by-page (`1`-indexed); `python-docx` extracts paragraphs and tables into logical 650-word sections; TXT/MD readers support UTF-8 with fallback encodings.
4. **Token-Bounded Chunking:** Paragraph-aware sliding window (`chunk_size=800` tokens, `chunk_overlap=120` tokens approximated at `1.33` tokens/word) preserving `document_id`, `filename`, `page_number`, and `chunk_index`.
5. **Local Embedding Generation:** Thread-safe singleton `SentenceTransformer("all-MiniLM-L6-v2")` preferring cached local weights (`local_files_only=True` first) to generate 384-dimensional L2-normalised vectors.
6. **Verified Sample Ingestion:** The three synthetic PDFs (*Academic Policy*: 4 pages / 4 chunks; *Assessment Guidelines*: 3 pages / 3 chunks; *Student Support FAQ*: 3 pages / 3 chunks) yield exactly **10 indexed vectors** in ChromaDB.

---

## 9. ChromaDB Vector Retrieval

- **Persistence:** `chromadb.PersistentClient(path="data/chroma_db")` stores vectors and chunk metadata (`document_id`, `filename`, `file_hash`, `page_number`, `chunk_index`, `token_estimate`, `is_sample`).
- **Cosine Similarity:** Collection is initialised with `metadata={"hnsw:space": "cosine"}`. ChromaDB cosine distance $d \in [0, 2]$ is converted to bounded similarity $s = \max(0.0, \min(1.0, 1.0 - d))$.
- **Lifecycle Synchronisation:** Deleting or reprocessing a document removes all associated vectors via `collection.delete(where={"document_id": doc_id})` and cleans local files safely inside `data/uploads/`.

---

## 10. SQLite Database Architecture

Defined in [`schema.sql`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/database/schema.sql) and managed via parameterised queries with `PRAGMA foreign_keys = ON;` in [`DatabaseManager`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/database/db.py#L22-L351):

| Table | Purpose | Key Columns & Integrity |
| :--- | :--- | :--- |
| **`documents`** | File registry & ingestion status | `id`, `filename`, `file_hash` (`UNIQUE`), `page_count`, `chunk_count`, `status`, `is_sample` |
| **`query_logs`** | Anonymised query telemetry | `id`, `session_id` (random UUID), `query_text`, `query_category`, `topic`, `response_time`, `supported_status`, `cited_documents`, `is_synthetic` |
| **`feedback`** | Helpful / unhelpful ratings | `id`, `query_id` (`FK -> query_logs.id ON DELETE CASCADE`), `rating` (`CHECK` constraint), `is_synthetic` |
| **`evaluation_results`** | Benchmark run audit history | `id`, `run_id`, `test_case_id`, `retrieval_result`, `context_coverage_score`, `citation_result`, `groundedness_review` |
| **`governance_settings`** | Non-secret runtime defaults | `key` (`PK`), `value`, `updated_at` (rejects keys matching `key`/`secret`/`token`/`password`) |

---

## 11. Responsible AI and Hallucination Prevention

EduPilot AI implements eight core Responsible AI principles across its architecture:
1. **Prompt-Injection Isolation:** Retrieved chunks are wrapped in `<evidence>` XML delimiters and explicitly designated as **untrusted data only** inside the system prompt.
2. **Evidence Grounding & Refusal:** Institution-specific queries with zero chunks passing the hybrid gate never invoke the LLM; they deterministically return the insufficient-evidence fallback.
3. **Similarity Score Transparency:** UI cards explicitly state *"embedding similarity, not factual confidence"*.
4. **No Secret Persistence:** API keys are rejected from SQLite (`ValueError`) and redacted from all error strings.
5. **Clear Mode & AI Disclosure Badges:** Distinct visual badges separate *Evidence Grounded*, *General Academic Explanation*, *Insufficient Evidence Fallback*, *Demo Mode Preview*, *AI-Generated Response*, and *Live API Error*.
6. **Institutional Escalation Notice:** Persistent disclaimer reminds users to verify official policies and academic decisions with authorised university staff.

---

## 12. Assessment Feedback Functionality

[`AssessmentService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/assessment_service.py#L29-L162) compares a student draft against supplied assignment instructions and rubric lines:
- **Structured Output:** (A) Overall Feedback, (B) Criterion-Wise Evaluation (criterion, what submission demonstrates, what is missing, suggested improvement), (C) Writing & Structure (clarity, organisation, evidence, referencing reminders), and (D) Recommended Next Steps.
- **Academic Integrity Guardrails:** Prompt rules and Demo Mode logic explicitly prohibit predicting official grades, assigning numeric marks, fabricating unprovided rubric criteria, or writing completed assignments for submission. Every report opens with a mandatory **Formative Feedback Notice** requiring human judgement.

---

## 13. Faculty Analytics Dashboard

[`AnalyticsService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/analytics_service.py#L31-L263) aggregates telemetry from SQLite into six Plotly visualisations:
1. Daily Query Trend
2. Query Category Distribution
3. Helpful vs. Unhelpful Feedback
4. Top Queried Academic Topics
5. Document Usage Ranking
6. Unsupported Query Trend

**Privacy & Labelling Controls:** Individual student identities and raw conversation logs are never displayed in Faculty Insights. Synthetic demonstration records (`48` seeded records flagged `is_synthetic=1`) can be toggled on or off, and CSV exports contain only aggregated dimensions.

---

## 14. Evaluation Framework and Benchmark Results

### Methodology & Distinction of Evidence Types
The benchmark in [`evaluation/test_cases.json`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/evaluation/test_cases.json) comprises **32 synthetic test cases** across six categories (*Direct Factual*, *Page-Level Citation*, *Multi-Section*, *Ambiguous*, *Unsupported*, *Misleading Assumption*).

> **Important Distinction:** The full 32-case benchmark reported below (`run_id: eval-23018769`, saved in [`evaluation_results.csv`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/evaluation/evaluation_results.csv)) was executed in **Demo Mode** (testing local embeddings, ChromaDB retrieval, hybrid gating, citation presence, and unsupported fallback without remote LLM latency). **Formal human-reviewed groundedness evaluation has not yet been conducted** and is explicitly labelled `Not Conducted (Requires Human Review)`.

| Metric | Result (`eval-23018769`, Demo Mode) | Scope & Notes |
| :--- | :--- | :--- |
| **Total Benchmark Cases** | `32` | 27 supported + 5 unsupported cases |
| **Retrieval Pass Rate** | **`96.9%`** (`31 / 32`) | 1 miss (`TC-21`: conversational phrasing scored `0.277 < 0.32` threshold) |
| **Unsupported-Question Handling** | **`100.0%`** (`5 / 5`) | `TC-24`–`TC-28` (including `TC-26` `BUS301`) all triggered fallback |
| **Citation Correctness** | **`92.6%`** (`25 / 27`) | Verified expected doc + page (`TC-21` missed; `TC-23` matched alternate valid page) |
| **Context Coverage** | **`93.2%`** overall (`92.0%` supported) | Fraction of expected policy keywords present in retrieved chunks |
| **Human-Reviewed Groundedness** | **Not Conducted** | Flagged `Requires Human Review`; no fabricated truthfulness score |
| **Average Pipeline Latency** | `0.035 s` | Local retrieval + extractive Demo preview only (live LLM latency measured separately in Section 7: `1.64s–3.61s`) |

---

## 15. Automated Testing Results

Command executed after all final fixes: `pytest -c pytest.ini tests -v` — **23 passed, 0 failed** in **`37.88s`**:

| Test Suite File | Count | Scope Verified |
| :--- | :--- | :--- |
| [test_database.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_database.py) | `3 passed` | SQLite CRUD, foreign-key feedback constraints, privacy-safe CSV export |
| [test_document_processing.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_document_processing.py) | `3 passed` | Validation, path sanitisation, PDF/DOCX/MD extraction, SHA-256 deduplication, reprocessing, deletion |
| [test_llm_integration.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_llm_integration.py) | `6 passed` | Isolated Demo Mode, `.env` model precedence, mocked `google-genai` SDK shape, secret redaction without Demo fallback, invalid model rejection, and **live Gemini API smoke test** (`gemini-3.5-flash-lite`) |
| [test_rag.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_rag.py) | `3 passed` | Grounded retrieval, unsupported fallback, Assessment Feedback formatting, 5-case evaluation slice |
| [test_rag_regression.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_rag_regression.py) | `5 passed` | Valid citations, 5 generic-overlap unsupported traps (`TC-26`, `PHYS202`, etc.), ambiguous/misleading queries, multi-document retrieval, full upload-to-analytics E2E workflow |
| [test_security.py](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/tests/test_security.py) | `3 passed` | SQLite secret rejection, `.env.example` placeholder safety, `<evidence>` prompt-injection boundary |

Additionally, `streamlit.testing.v1.AppTest` verified that all **7 Streamlit UI pages** render with zero exceptions.

---

## 16. Technical Challenges and How They Were Resolved

1. **Generic Institutional Term Overlap (`TC-26` False Positive):**
   - *Challenge:* Queries like *"Which room number is the BUS301 Corporate Finance final exam scheduled in this semester?"* shared generic academic terms (`final`, `exam`, `scheduled`) with policy pages, scoring `0.366` cosine similarity and bypassing simple similarity thresholds.
   - *Resolution:* Implemented alphanumeric unit-code matching (`BUS301`) and high-specificity term filtering (excluding `COMMON_ACADEMIC_CONTEXT_WORDS`) in [`RAGService.retrieve`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/rag_service.py#L204-L287), raising unsupported handling from `80.0%` to `100.0%` without hurting valid queries.
2. **Test Environment Leakage from `.env`:**
   - *Challenge:* `load_dotenv()` inside `get_api_key()` re-populated `os.environ` from the developer's `.env` during `monkeypatch.delenv` Demo Mode tests.
   - *Resolution:* Replaced `load_dotenv` side-effects with scoped `dotenv_values(self.env_file)` on `AppConfig`, allowing tests to pass `env_file=None` cleanly.
3. **Deprecated & High-Demand Gemini Models:**
   - *Challenge:* `gemini-2.5-flash` returned `404 NOT_FOUND` for new accounts, while Google's recommended `gemini-3.8-flash` experienced `503 UNAVAILABLE` demand spikes during verification.
   - *Resolution:* Updated the default model to `gemini-3.8-flash`, expanded the validated whitelist to include `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`, verified `.env` override support with `gemini-3.5-flash-lite`, and disabled silent Demo Mode fallbacks when a live provider errors.
4. **Non-Deterministic Sample PDF Hashes:**
   - *Challenge:* ReportLab creation timestamps changed PDF SHA-256 hashes on regeneration, causing duplicate vector ingestion (`20` instead of `10` vectors).
   - *Resolution:* Enabled `invariant=1` in [`generate_sample_pdfs.py`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/scripts/generate_sample_pdfs.py#L77-L86) for byte-identical deterministic PDFs.

---

## 17. Technology Choices and Their Justification

- **RAG over Fine-Tuning:** University policies change every semester and require exact page citations; RAG updates knowledge instantaneously via document ingestion without retraining weights.
- **ChromaDB (Local Persistent) over Managed Vector DB:** Zero external infrastructure setup for portfolio demonstrations while supporting persistent cosine HNSW search and metadata filtering (`where={"document_id": ...}`).
- **Local `SentenceTransformer` (`all-MiniLM-L6-v2`):** Eliminates embedding API cost/latency and keeps document chunk vectorisation local.
- **Streamlit + Plotly:** Rapidly delivers an executive SaaS UI with isolated per-session state and interactive analytics in pure Python.

---

## 18. Limitations and Future Enhancements

### Current Limitations
- **Not Production-Hardened:** Single-node SQLite and local ChromaDB do not support multi-tenant high-concurrency campus traffic or SSO authentication.
- **Live OpenAI Untested:** OpenAI SDK integration is implemented but not live-tested against OpenAI endpoints.
- **Human Groundedness Review Pending:** All 32 benchmark cases remain flagged `Requires Human Review`; live Gemini RAG prose accuracy has not been formally scored by human annotators across all 32 cases.
- **Conversational Recall Edge Case (`TC-21`):** Highly colloquial paraphrases with low embedding similarity (`0.277 < 0.32`) can miss retrieval.
- **No OCR for Scanned PDFs:** Image-only PDFs without embedded text require OCR preprocessing.

### Future Enhancements
- Hybrid BM25 + dense retrieval with cross-encoder reranking to boost recall on conversational queries (`TC-21`).
- OCR ingestion pipeline (Tesseract / multimodal extraction) for scanned syllabi.
- Enterprise SSO (SAML/OIDC) and Role-Based Access Control separating student, faculty, and administrator views.
- Human-in-the-loop groundedness annotation UI inside the Evaluation Suite.

---

## 19. Potential Institutional Applications

Without claiming measured real-world impact, this architecture illustrates four potential university use cases for Deloitte Education Practice engagements:
1. **Student Policy & Enrolment Triage:** Citation-grounded self-service over handbooks, extension policies, and appeals rules.
2. **Pre-Submission Academic Skills Support:** Rubric-aligned formative draft feedback that reinforces referencing and structure without generating graded work.
3. **Knowledge Gap & Curriculum Insights:** Aggregated unsupported-query dashboards helping faculties identify ambiguous assessment instructions.
4. **AI Governance Sandboxing:** Demonstrating practical technical guardrails (similarity gates, untrusted-data boundaries, human escalation) ahead of enterprise deployment.

---

## 20. Five-Minute Product Demonstration Script

```mermaid
journey
    title Five-Minute Live Stakeholder Demonstration Flow
    section 1. Readiness Check (0:45)
      Open Settings & test Gemini connection: 5: Presenter
    section 2. Knowledge Hub & RAG (1:30)
      Verify 3 sample PDFs (10 vectors) & inspect chunks: 5: Presenter
    section 3. AI Study Assistant (1:30)
      Ask late penalty query -> show [p. 2] citation & feedback: 5: Presenter
      Ask BUS301 exam room -> show insufficient-evidence fallback: 5: Presenter
    section 4. Assessment & Insights (1:15)
      Load sample draft in Assessment Feedback -> show formative report: 5: Presenter
      Show Faculty Insights charts, Responsible AI & 32-case Eval: 5: Presenter
```

1. **0:00–0:45 — Overview & Settings:** Launch `streamlit run app.py`. Point out the portfolio disclaimer on **Overview**, then open **Settings** and click **Test Active Provider Connection** to show live `gemini-3.5-flash-lite` connectivity without exposing keys.
2. **0:45–2:00 — University Knowledge Hub:** Show the 3 ingested *Northbridge Metropolitan University* PDFs (`10` chunks/vectors) and explain SHA-256 deduplication and page-level metadata preservation.
3. **2:00–3:30 — AI Study Assistant (Grounded + Fallback):**
   - Ask: *"What is the late submission penalty per calendar day, and when must a short extension request be submitted?"* — highlight the separation of **Direct Evidence** (`[sample_academic_policy.pdf, p. 2]`) vs. **General Academic Explanation**, expand **Retrieved Evidence Sources** (noting embedding similarity ≠ factual confidence), and click **👍 Helpful**.
   - Ask: *"Which room number is the BUS301 Corporate Finance final exam scheduled in this semester?"* — demonstrate the deterministic **Insufficient Evidence Fallback**.
4. **3:30–4:15 — Assessment Feedback:** Click **Load Sample Draft & Rubric**, generate formative feedback, and highlight the no-grade-prediction and academic integrity safeguards.
5. **4:15–5:00 — Faculty Insights, Responsible AI & Evaluation:** Show aggregated Plotly charts (toggling synthetic vs. live records), the 8 Responsible AI principles, and the 32-case RAG Evaluation Suite (`96.9%` retrieval, `100%` unsupported handling).

---

## 21. Potential Deloitte Interview Questions and Technical Explanations

1. **"How do you prevent an AI student assistant from hallucinating university policies?"**  
   *Answer:* Through a three-layer defence: (1) intent classification identifying institution-specific queries, (2) a hybrid lexical-semantic retrieval gate checking cosine similarity, explicit unit/course codes, and high-specificity term overlap before allowing LLM synthesis, and (3) untrusted `<evidence>` prompt boundaries requiring inline `[Document, p. X]` citations—plus deterministic refusal when evidence is insufficient.
2. **"Why did you build a provider abstraction instead of calling Gemini directly everywhere?"**  
   *Answer:* Higher-education clients often have shifting cloud procurement standards (Google Cloud vs. Azure OpenAI) or model deprecations (as observed when `gemini-2.5-flash` returned 404). Isolating SDK calls inside [`LLMService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/llm_service.py#L28-L202) lets the platform switch providers, models, and Demo Mode cleanly without touching RAG, citation, or UI code.
3. **"How do you balance faculty visibility with student privacy?"**  
   *Answer:* Student chat history lives strictly in isolated Streamlit `session_state`, while SQLite `query_logs` stores random session IDs and categorised topic labels. [`AnalyticsService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/analytics_service.py#L31-L263) exposes only aggregated counts, trends, and unsupported-topic themes—never student identities or private conversation transcripts.
4. **"What would it take to scale this prototype for a 40,000-student university?"**  
   *Answer:* Replace local SQLite/ChromaDB with managed Postgres + pgvector (or managed vector search), add hybrid BM25 + cross-encoder reranking, integrate institutional SSO (SAML/OIDC) and LMS connectors (Canvas/Moodle), add OCR for scanned PDFs, and establish a formal human-in-the-loop groundedness audit workflow.
