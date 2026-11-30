# EduPilot AI — Technical & Stakeholder Interview Preparation Guide

**Context:** Deloitte Technology & Transformation – Education Practice (AI in Education)  
**Purpose:** Concise, honest, interview-ready explanations for technical AI engineering panels and non-technical university/consulting stakeholders.

---

## 1. How RAG (Retrieval-Augmented Generation) Works

RAG connects a Large Language Model (LLM) to an external, updatable knowledge base at query time rather than relying solely on knowledge baked into the model's weights during pre-training:

1. **Offline Ingestion:** Institutional documents (PDF, DOCX, TXT, MD) are parsed page-by-page, cleaned, split into overlapping chunks (`800` tokens with `120` token overlap in EduPilot AI), converted into dense vector embeddings via `all-MiniLM-L6-v2`, and stored alongside source metadata (`filename`, `page_number`) in ChromaDB.
2. **Online Retrieval:** A student's question is embedded into the same vector space. ChromaDB retrieves the closest chunks by cosine similarity, and EduPilot AI's relevance gate filters out weak or lexically mismatched matches.
3. **Grounded Generation:** Only approved passages are injected into the LLM prompt inside `<evidence>` tags, instructing the model to answer using that evidence and cite `[Document Name, p. X]`.

---

## 2. What Embeddings Are

An **embedding** is a fixed-length numerical vector (384 floating-point numbers in `all-MiniLM-L6-v2`) that encodes the semantic meaning of a text passage. Texts with similar meanings—even if phrased slightly differently (e.g., *"late submission deduction"* vs. *"penalty for handing work in past the deadline"*)—map to vectors pointing in similar directions. Measuring **cosine similarity** between the query vector and chunk vectors quantifies semantic proximity on a `[0, 1]` scale.

> **Critical Caveat:** Cosine similarity measures *semantic closeness*, **not** factual truth or logical entailment. EduPilot AI explicitly labels retrieved scores as *embedding similarity, not factual confidence*.

---

## 3. Why ChromaDB Was Selected

- **Zero-Ops Local Persistence:** Runs embedded inside Python with `PersistentClient`, requiring no Docker clusters or cloud provisioning for a portfolio/departmental demonstration.
- **Native Cosine HNSW Index & Metadata Filtering:** Supports `hnsw:space: cosine` out of the box and allows clean `where={"document_id": doc_id}` deletions and reprocessing without rebuilding the entire index.
- **Clean Migration Path:** Because vector calls are encapsulated inside [`DocumentProcessor`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/document_processor.py#L75-L343) and [`RAGService`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/rag_service.py#L103-L469), swapping ChromaDB for pgvector, Qdrant, or Pinecone in an enterprise rollout requires minimal refactoring.

---

## 4. Why RAG Was Selected Instead of Fine-Tuning

| Dimension | RAG (Chosen) | Fine-Tuning |
| :--- | :--- | :--- |
| **Policy Freshness** | Instant: upload/reprocess updated PDFs in seconds | Slow & costly: requires dataset curation and retraining each semester |
| **Verifiable Citations** | Native: exact `filename` and `page_number` metadata per chunk | Difficult: models cannot reliably cite exact page numbers from weights |
| **Hallucination Control** | Deterministic refusal when no relevant chunk passes the gate | Still prone to confident fabrication on edge-case facts |
| **Access & Deletion** | Delete a single document's vectors immediately | Cannot cleanly "unlearn" one revoked policy |

Fine-tuning teaches *style or domain tone*; RAG supplies *verifiable, mutable institutional facts*.

---

## 5. How Hallucinations Are Reduced

EduPilot AI reduces (though cannot mathematically eliminate) hallucinations through four layered controls:
1. **Intent Separation:** Distinguishes general conceptual questions from institution-specific questions that strictly require document evidence.
2. **Threshold + Sufficiency Gating:** Blocks ungrounded institutional queries before the LLM is ever called.
3. **Untrusted `<evidence>` Prompt Framing:** Separates Direct Evidence from General Academic Explanation and forbids fabricating dates, marks, or citations—while defending against prompt injections inside uploaded files.
4. **Formative-Only Assessment Guardrails:** Prohibits grade prediction or invented rubric criteria in the Assessment Feedback module.

---

## 6. How the Retrieval Relevance Gate Works

In [`RAGService.retrieve`](file:///C:/Users/Manish%20Garg/.gemini/antigravity/scratch/EduPilot-AI/services/rag_service.py#L204-L287), dense cosine similarity alone proved insufficient because out-of-scope campus questions (e.g., *"BUS301 Corporate Finance final exam room"*) share generic words (`final`, `exam`, `scheduled`, `student`) with real policies. EduPilot AI applies four sequential checks:
1. **Cosine Similarity Threshold:** Rejects chunks below `0.32`.
2. **Explicit Unit/Course Code Match:** Extracts alphanumeric codes (`BUS301`, `PHYS202`); if queried codes are absent from a chunk, that chunk is rejected.
3. **Domain-Term Lexical Ratio:** When cosine similarity `< 0.62` and at least 2 specific terms exist, requires `>= 30%` term overlap.
4. **High-Specificity Anchor Check:** Filters out generic academic context words (`exam`, `final`, `scheduled`, `deadline`, `fee`) and requires at least one high-specificity subject/target term when cosine similarity `< 0.55`.

This lifted unsupported-question handling on the 32-case synthetic benchmark from **80.0%** to **100.0%** (`5/5`).

---

## 7. How the System Handles Unsupported Questions

When an institution-specific question yields zero chunks passing the retrieval gate:
- `RAGService.answer_question()` short-circuits before calling Gemini/OpenAI.
- It logs `supported_status = "insufficient_evidence"` (so Faculty Insights surfaces it as a potential knowledge gap).
- It returns an explicit fallback message informing the student that the uploaded knowledge base lacks sufficient evidence, suggesting document upload or verification with authorised university staff.

---

## 8. Explaining the Architecture to a Non-Technical Stakeholder

> *"Think of EduPilot AI like a diligent university advisor who only answers policy questions by opening the official rulebook in front of them.*
>
> *When a university uploads its policy PDFs, EduPilot AI indexes every page into a searchable library. When a student asks a question, the system first checks whether the library actually contains a relevant page. If it does, the AI summarises that exact page and prints the document name and page number so the student can verify it. If the rulebook doesn't cover the topic—like a parking fee or an exam room schedule—the system refuses to guess and tells the student to check with university staff.*
>
> *Meanwhile, faculty get an anonymised dashboard showing which topics students ask about most and where the handbook is missing answers—without ever seeing private student conversations."*

---

## 9. How to Discuss Limitations Honestly

In a Deloitte consulting or engineering interview, credibility comes from stating boundaries clearly:
1. **Portfolio Demonstration Only:** Tested on three synthetic *Northbridge Metropolitan University* PDFs (`10` indexed vectors), not real institutional handbooks or live student cohorts.
2. **Evaluation Scope:** All **23 automated `pytest` tests** passed and the **32-case Demo Mode benchmark** achieved `96.9%` retrieval / `100%` unsupported handling, while live Gemini integration was verified end-to-end with **`gemini-3.5-flash-lite`** (`gemini-3.8-flash` hit temporary `503` high-demand errors during verification). However, **OpenAI live API calls were not tested**, and **formal human-reviewed groundedness scoring has not yet been conducted**.
3. **Recall vs. Precision Trade-off:** Conversational paraphrases (`TC-21`) missed at the `0.32` threshold (`0.277`), showing why enterprise deployments benefit from hybrid BM25 + cross-encoder reranking.
4. **Enterprise Scaling Requirements:** Moving from prototype to campus production requires managed Postgres/vector infrastructure, OCR for scanned PDFs, SSO/RBAC, and formal privacy/accessibility compliance audits.
