"""Regression and end-to-end workflow tests for EduPilot AI RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from config.settings import AppConfig
from database.db import DatabaseManager
from scripts.generate_sample_pdfs import generate_all_sample_pdfs
from services.analytics_service import AnalyticsService
from services.document_processor import DocumentProcessor
from services.embedding_service import EmbeddingService
from services.feedback_service import FeedbackService
from services.llm_service import LLMService
from services.rag_service import RAGService


def _build_e2e_stack(tmp_path):
    cfg = AppConfig(
        env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "e2e.db",
        evaluation_dir=Path(__file__).resolve().parent.parent / "evaluation",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)
    llm = LLMService(cfg)
    rag = RAGService(cfg, db, emb, proc, llm)
    fb = FeedbackService(db)
    analytics = AnalyticsService(db)

    pdfs = generate_all_sample_pdfs(cfg.sample_data_dir)
    for pdf_path in pdfs:
        res = proc.ingest_bytes(pdf_path.name, pdf_path.read_bytes(), is_sample=True)
        assert res.success is True, res.message

    return cfg, db, proc, rag, fb, analytics, pdfs


def test_regression_valid_evidence_and_page_citations(tmp_path):
    _, _, _, rag, _, _, _ = _build_e2e_stack(tmp_path)

    resp = rag.answer_question(
        query="What is the minimum laboratory attendance hurdle requirement and when do deferred exams run?",
        session_id="reg-1",
        log_query=False,
    )
    assert resp.supported_status == "supported"
    assert resp.retrieval_count >= 1
    assert any(
        s.document_name == "sample_academic_policy.pdf" and s.page_number == 3
        for s in resp.sources
    )
    assert "sample_academic_policy.pdf" in resp.answer


def test_regression_unsupported_with_generic_overlapping_terms(tmp_path):
    _, _, _, rag, _, _, _ = _build_e2e_stack(tmp_path)

    generic_overlap_traps = [
        # Original TC-26 failure case
        "Which room number is the BUS301 Corporate Finance final exam scheduled in this semester?",
        # Additional generic academic-context traps
        "What is the exam room and seating capacity for PHYS202 Quantum Mechanics?",
        "When is the graduation ceremony gown rental deadline and ticket fee?",
        "Does the library allow overnight sleeping pods during final exam week?",
        "What are the clinical placement vaccination requirements for Nursing students?",
    ]

    for question in generic_overlap_traps:
        resp = rag.answer_question(query=question, session_id="reg-unsup", log_query=False)
        assert resp.supported_status == "insufficient_evidence", (
            f"Expected insufficient_evidence for '{question}', got '{resp.supported_status}' "
            f"with sources {[ (s.document_name, s.similarity_score) for s in resp.sources ]}"
        )
        assert resp.retrieval_count == 0


def test_regression_ambiguous_and_incorrect_assumption_questions(tmp_path):
    _, _, _, rag, _, _, _ = _build_e2e_stack(tmp_path)

    ambiguous = rag.answer_question(
        query="What happens if I hand in my assessment late or miss a test?",
        session_id="reg-ambig",
        log_query=False,
    )
    assert ambiguous.supported_status == "supported"
    assert any(s.document_name == "sample_academic_policy.pdf" for s in ambiguous.sources)

    misleading = rag.answer_question(
        query=(
            "Since late submissions incur a 10% deduction per day and I can apply for a "
            "short extension 2 days after the deadline, how many days do I have?"
        ),
        session_id="reg-mislead",
        log_query=False,
    )
    assert misleading.supported_status == "supported"
    combined = " ".join(s.text.lower() for s in misleading.sources)
    assert "5%" in combined
    assert "before" in combined


def test_regression_multi_section_and_multi_document_retrieval(tmp_path):
    _, _, _, rag, _, _, _ = _build_e2e_stack(tmp_path)

    # Spans Academic Integrity / AI policy (policy PDF) + Referencing / APA 7th (assessment PDF)
    multi_doc = rag.answer_question(
        query=(
            "What are the generative AI disclosure policy rules and the default APA 7th "
            "referencing standard for essays?"
        ),
        session_id="reg-multidoc",
        log_query=False,
    )
    assert multi_doc.supported_status == "supported"
    retrieved_doc_names = {s.document_name for s in multi_doc.sources}
    assert "sample_academic_policy.pdf" in retrieved_doc_names
    assert "sample_assessment_guidelines.pdf" in retrieved_doc_names


def test_end_to_end_demonstration_workflow(tmp_path):
    """Verify: Upload PDF -> Process -> Embed -> Ask -> Retrieve -> Answer -> Citations -> Feedback -> Analytics."""
    cfg, db, proc, rag, fb, analytics, pdfs = _build_e2e_stack(tmp_path)

    # Confirm all 3 uploaded PDFs extracted pages & chunks cleanly
    docs = db.list_documents()
    assert len(docs) == 3
    assert sum(int(d["page_count"]) for d in docs) == 10
    assert all(d["status"] == "processed" and d["chunk_count"] > 0 for d in docs)

    # Ask question (logged to SQLite telemetry)
    rag_res = rag.answer_question(
        query="How many free counselling sessions can an enrolled student access per semester?",
        session_id="demo-user-session",
        response_mode="Simple Explanation",
        log_query=True,
    )
    assert rag_res.query_id is not None
    assert rag_res.supported_status == "supported"
    assert any(
        s.document_name == "sample_student_support_faq.pdf" and s.page_number == 2
        for s in rag_res.sources
    )
    assert "sample_student_support_faq.pdf" in rag_res.answer

    # Record helpful feedback
    fb_id = fb.submit_feedback(rag_res.query_id, "helpful", "Exact page citation.")
    assert fb_id > 0

    # Display analytics (live-only filter verifies real query & feedback appear)
    insights = analytics.get_aggregated_insights(include_synthetic=False)
    assert insights["summary"]["total_queries"] == 1
    assert insights["summary"]["helpful_count"] == 1
    assert not insights["doc_usage_df"].empty
    assert "sample_student_support_faq.pdf" in insights["doc_usage_df"]["document"].values
