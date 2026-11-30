"""Integration and RAG evaluation tests for EduPilot AI."""

from __future__ import annotations

from pathlib import Path

from config.settings import AppConfig
from database.db import DatabaseManager
from scripts.generate_sample_pdfs import generate_all_sample_pdfs
from services.assessment_service import AssessmentService
from services.document_processor import DocumentProcessor
from services.embedding_service import EmbeddingService
from services.evaluation_service import EvaluationService
from services.llm_service import LLMService
from services.rag_service import RAGService


def _setup_rag_env(tmp_path):
    cfg = AppConfig(
        env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "test.db",
        evaluation_dir=Path(__file__).resolve().parent.parent / "evaluation",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)
    llm = LLMService(cfg)
    rag = RAGService(cfg, db, emb, proc, llm)

    # Ingest all 3 synthetic sample PDFs
    for pdf_path in generate_all_sample_pdfs(cfg.sample_data_dir):
        res = proc.ingest_bytes(pdf_path.name, pdf_path.read_bytes(), is_sample=True)
        assert res.success is True

    return cfg, db, proc, rag


def test_rag_grounded_retrieval_citations_and_unsupported_fallback(tmp_path):
    cfg, db, _, rag = _setup_rag_env(tmp_path)

    # 1. Supported institutional policy question
    resp = rag.answer_question(
        query="What is the late submission penalty per calendar day?",
        session_id="test-sess-1",
        response_mode="Detailed Learning",
    )
    assert resp.supported_status == "supported"
    assert resp.retrieval_count >= 1
    assert any(s.document_name == "sample_academic_policy.pdf" and s.page_number == 2 for s in resp.sources)
    assert "sample_academic_policy.pdf" in resp.answer

    # 2. Unsupported institutional question triggers fallback
    unsupported = rag.answer_question(
        query="What is the annual cost of an on-campus student parking permit?",
        session_id="test-sess-1",
        response_mode="Simple Explanation",
    )
    assert unsupported.supported_status == "insufficient_evidence"
    assert unsupported.retrieval_count == 0
    assert "does **not** contain sufficient" in unsupported.answer

    # 3. General academic concept question
    general = rag.answer_question(
        query="Explain Bayes' theorem in simple language with an example.",
        session_id="test-sess-1",
        response_mode="Simple Explanation",
    )
    assert general.supported_status in ("general_explanation", "supported")


def test_assessment_feedback_module(tmp_path):
    cfg = AppConfig(
        env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "test.db",
        evaluation_dir=tmp_path / "eval",
    )
    llm = LLMService(cfg)
    svc = AssessmentService(cfg, llm)

    result = svc.evaluate_draft(
        instructions="Evaluate privacy and accuracy risks of university chatbots.",
        rubric="1. Thesis clarity\n2. Evidence and citations\n3. Governance analysis",
        draft_text="University chatbots improve 24/7 support. However, privacy and hallucination risks remain.",
        course_name="INFO304",
    )
    assert "Formative Feedback Notice" in result.report_markdown
    assert "A. Overall Feedback" in result.report_markdown
    assert "B. Criterion-Wise Evaluation" in result.report_markdown
    assert "C. Writing and Structure" in result.report_markdown
    assert "D. Recommended Next Steps" in result.report_markdown
    assert len(result.extracted_criteria) == 3


def test_evaluation_suite_subset(tmp_path):
    cfg, db, _, rag = _setup_rag_env(tmp_path)
    # Write evaluation_results.csv to tmp_path so repo file stays clean during unit test
    cfg.evaluation_dir = tmp_path / "eval_out"
    cfg.evaluation_dir.mkdir(parents=True, exist_ok=True)
    eval_svc = EvaluationService(cfg, db, rag)

    repo_cases = eval_svc.load_test_cases(
        Path(__file__).resolve().parent.parent / "evaluation" / "test_cases.json"
    )
    assert len(repo_cases) >= 30

    # Run a representative slice covering factual, page citation, and unsupported cases
    sample_slice = [c for c in repo_cases if c["id"] in ("TC-01", "TC-07", "TC-09", "TC-24", "TC-29")]
    output = eval_svc.run_evaluation(test_cases=sample_slice)
    assert output["summary"]["total_cases"] == 5
    assert output["summary"]["retrieval_pass_rate"] >= 80.0
    assert output["summary"]["unsupported_pass_rate"] == 100.0
    assert (cfg.evaluation_dir / "evaluation_results.csv").exists()
