"""Tests for Streamlit secrets, Public Demo Mode, rate limits, sample seeding, and caching."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app as app_module
from config.settings import AppConfig
from database.db import DatabaseManager
from services.document_processor import DocumentProcessor, PublicDemoPermissionError
from services.embedding_service import EmbeddingService
from services.evaluation_service import EvaluationService
from services.llm_service import LLMService
from services.rag_service import RAGService
from services.rate_limiter import SessionRateLimiter, get_session_rate_limiter


def _isolated_cfg(tmp_path, **kwargs) -> AppConfig:
    return AppConfig(
        env_file=None,
        use_streamlit_secrets=False,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "deploy_test.db",
        evaluation_dir=tmp_path / "eval",
        **kwargs,
    )


def test_streamlit_secrets_configuration_and_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("EDUPILOT_PUBLIC_DEMO_MODE", raising=False)
    monkeypatch.delenv("EDUPILOT_SESSION_LLM_LIMIT", raising=False)

    fake_secrets = {
        "GEMINI_API_KEY": "AIzaFakeSecretFromStreamlitSecrets123",
        "EDUPILOT_PUBLIC_DEMO_MODE": "true",
        "EDUPILOT_SESSION_LLM_LIMIT": "7",
        "gemini": {"EDUPILOT_GEMINI_MODEL": "gemini-3.5-flash-lite"},
    }
    monkeypatch.setattr(st, "secrets", fake_secrets)

    cfg = AppConfig(
        env_file=None,
        use_streamlit_secrets=True,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "secrets.db",
        evaluation_dir=tmp_path / "eval",
    )

    assert cfg.is_provider_configured("gemini") is True
    assert cfg.get_api_key("gemini") == "AIzaFakeSecretFromStreamlitSecrets123"
    assert cfg.public_demo_mode is True
    assert cfg.session_llm_limit == 7
    assert cfg.gemini_model == "gemini-3.5-flash-lite"

    # Secret value must never appear in safe diagnostics
    safe_str = str(cfg.to_safe_dict())
    assert "AIzaFakeSecretFromStreamlitSecrets123" not in safe_str


def test_demo_mode_without_api_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = _isolated_cfg(tmp_path)
    assert cfg.is_provider_configured("gemini") is False
    assert cfg.is_provider_configured("openai") is False
    assert cfg.get_api_key() is None


def test_public_demo_mode_permissions_and_ui_controls(tmp_path, monkeypatch):
    # Override keys with placeholder values so AppTest runs without hitting live API
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    monkeypatch.setenv("EDUPILOT_PUBLIC_DEMO_MODE", "true")

    cfg = _isolated_cfg(tmp_path, public_demo_mode=True)
    assert cfg.can_upload_documents() is False
    assert cfg.can_delete_documents() is False
    assert cfg.can_modify_settings() is False
    assert cfg.can_persist_telemetry() is False

    at = AppTest.from_file(str(app_module.__file__), default_timeout=60)
    at.run()
    assert not at.exception

    # Navigate to University Knowledge Hub -> uploads disabled & delete/reprocess buttons disabled
    at.sidebar.radio[0].set_value("University Knowledge Hub").run()
    assert not at.exception
    warnings_text = " ".join(w.value for w in at.warning)
    assert "Document uploads are disabled in **Public Demo Mode**" in warnings_text

    del_buttons = [b for b in at.button if b.key and b.key.startswith("del_")]
    reproc_buttons = [b for b in at.button if b.key and b.key.startswith("reproc_")]
    assert len(del_buttons) >= 3
    assert all(b.disabled for b in del_buttons)
    assert all(b.disabled for b in reproc_buttons)

    # Navigate to Settings -> read-only notice and Apply button disabled
    at.sidebar.radio[0].set_value("Settings").run()
    assert not at.exception
    infos_text = " ".join(i.value for i in at.info)
    assert "Public Demo Mode (Read-Only)" in infos_text
    assert not any("Test Active Provider Connection" in b.label for b in at.button)

    # Navigate to Responsible AI -> governance read-only notice
    at.sidebar.radio[0].set_value("Responsible AI").run()
    assert not at.exception
    assert any("Public Demo Mode (Read-Only)" in i.value for i in at.info)


def test_per_session_rate_limiter_enforced_and_isolated():
    sess_a = {}
    sess_b = {}

    limiter_a = get_session_rate_limiter(sess_a, limit=2)
    limiter_b = get_session_rate_limiter(sess_b, limit=2)

    assert limiter_a.can_make_request() is True
    ok1, _ = limiter_a.consume(1)
    ok2, _ = limiter_a.consume(1)
    ok3, msg3 = limiter_a.consume(1)

    assert ok1 is True
    assert ok2 is True
    assert ok3 is False
    assert "limit reached (2/2)" in msg3
    assert limiter_a.remaining() == 0

    # Separate session remains unaffected
    assert limiter_b.remaining() == 2
    assert limiter_b.can_make_request() is True


def test_idempotent_sample_kb_ingestion(tmp_path):
    cfg = _isolated_cfg(tmp_path)
    db = DatabaseManager(cfg.db_path)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)

    first = proc.ensure_sample_knowledge_base()
    assert len(first) == 3
    assert sum(1 for r in first if r.success) == 3
    assert db.get_document_count() == 3
    assert proc.get_collection().count() == 10

    # Second run must create zero new docs and zero duplicate vectors
    second = proc.ensure_sample_knowledge_base()
    assert len(second) == 3
    assert all(r.is_duplicate for r in second)
    assert db.get_document_count() == 3
    assert proc.get_collection().count() == 10


def test_cached_resource_reuse(tmp_path):
    emb1 = app_module.get_cached_embedding_service("all-MiniLM-L6-v2")
    emb2 = app_module.get_cached_embedding_service("all-MiniLM-L6-v2")
    assert emb1 is emb2

    c_dir = str(tmp_path / "cached_chroma")
    cli1 = app_module.get_cached_chroma_client(c_dir)
    cli2 = app_module.get_cached_chroma_client(c_dir)
    assert cli1 is cli2


def test_service_level_blocks_in_public_demo_mode(tmp_path):
    cfg = _isolated_cfg(tmp_path, public_demo_mode=True)
    db = DatabaseManager(cfg.db_path, public_demo_mode=True)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)
    llm = LLMService(cfg)
    rag = RAGService(cfg, db, emb, proc, llm)
    eval_svc = EvaluationService(cfg, db, rag)

    # 1. Authorised synthetic sample loading works and is idempotent
    sample_res = proc.ensure_sample_knowledge_base()
    assert sum(1 for r in sample_res if r.success) == 3
    assert db.get_document_count() == 3
    assert proc.get_collection().count() == 10
    sample_doc_id = int(db.list_documents()[0]["id"])

    # 2. Direct upload attempts (normal or spoofed is_sample=True) fail with permission error
    with pytest.raises(PublicDemoPermissionError):
        proc.ingest_bytes("public_upload.txt", b"Public attempt.", is_sample=False)
    with pytest.raises(PublicDemoPermissionError):
        proc.ingest_bytes("spoofed_sample.txt", b"Spoofed attempt.", is_sample=True)
    assert db.get_document_count() == 3
    assert list(cfg.uploads_dir.glob("*public_upload*")) == []
    assert list(cfg.uploads_dir.glob("*spoofed_sample*")) == []

    # 3. Direct delete & reprocess attempts fail with permission error
    with pytest.raises(PublicDemoPermissionError):
        proc.delete_document(sample_doc_id)
    with pytest.raises(PublicDemoPermissionError):
        proc.reprocess_document(sample_doc_id)
    assert db.get_document_count() == 3
    assert proc.get_collection().count() == 10

    # 4. DatabaseManager.set_setting and clear_synthetic_telemetry blocked in Public Demo Mode
    with pytest.raises(PermissionError):
        db.set_setting("llm_provider", "openai")
    with pytest.raises(PermissionError):
        db.clear_synthetic_telemetry()

    # 5. RAGService cannot persist query logs even when log_query=True (default)
    rag_res = rag.answer_question(
        query="What is the late submission penalty per calendar day?",
        session_id="pub-sess",
        log_query=True,
    )
    assert rag_res.query_id is None
    assert len(db.get_query_logs(include_synthetic=False)) == 0

    # 6. EvaluationService cannot persist evaluation results or CSV even when persist_results=True
    eval_out = eval_svc.run_evaluation(
        test_cases=[
            {
                "id": "TC-PUB",
                "category": "Direct Factual",
                "question": "What is the late submission penalty per calendar day?",
                "expected_document": "sample_academic_policy.pdf",
                "expected_page": 2,
                "expected_keywords": ["5%", "calendar day"],
                "expect_unsupported": False,
            }
        ],
        persist_results=True,
    )
    assert eval_out["summary"]["total_cases"] == 1
    assert len(db.get_evaluation_results()) == 0
    assert not (cfg.evaluation_dir / "evaluation_results.csv").exists()


def test_non_public_mode_preserves_full_mutations(tmp_path):
    cfg = _isolated_cfg(tmp_path, public_demo_mode=False)
    db = DatabaseManager(cfg.db_path, public_demo_mode=False)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)

    res = proc.ingest_bytes("local_notes.md", b"# Notes\n\nGradient descent minimizes loss.")
    assert res.success is True
    assert db.get_document_count() == 1

    reproc = proc.reprocess_document(res.document_id, chunk_size=200, chunk_overlap=30)
    assert reproc.success is True

    db.set_setting("top_k", 4)
    assert db.get_all_settings()["top_k"] == 4

    deleted, _ = proc.delete_document(res.document_id)
    assert deleted is True
    assert db.get_document_count() == 0


def test_evaluation_batch_consumes_rate_limiter_per_live_request(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMockBatchTestKey123456")

    cfg = _isolated_cfg(tmp_path, public_demo_mode=False)
    cfg.llm_provider = "gemini"
    cfg.gemini_model = "gemini-3.5-flash-lite"
    db = DatabaseManager(cfg.db_path, public_demo_mode=False)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)
    proc.ensure_sample_knowledge_base()

    call_count = {"n": 0}

    class FakeModels:
        def generate_content(self, model, contents, config):
            call_count["n"] += 1
            return SimpleNamespace(text="Grounded answer [sample_academic_policy.pdf, p. 2].")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    import google.genai as real_genai

    monkeypatch.setattr(real_genai, "Client", FakeClient)

    rag = RAGService(cfg, db, emb, proc, LLMService(cfg))
    eval_svc = EvaluationService(cfg, db, rag)
    limiter = SessionRateLimiter(limit=1)

    cases = [
        {
            "id": "B-1",
            "category": "Direct Factual",
            "question": "What is the late submission penalty per calendar day?",
            "expected_document": "sample_academic_policy.pdf",
            "expected_page": 2,
            "expected_keywords": ["5%"],
            "expect_unsupported": False,
        },
        {
            "id": "B-2",
            "category": "Direct Factual",
            "question": "How long is a short extension?",
            "expected_document": "sample_academic_policy.pdf",
            "expected_page": 2,
            "expected_keywords": ["72-hour"],
            "expect_unsupported": False,
        },
    ]

    out = eval_svc.run_evaluation(
        test_cases=cases,
        persist_results=False,
        allow_live_llm=True,
        rate_limiter=limiter,
    )
    # Only 1 live call executed; 2nd case automatically fell back to Demo Mode
    assert call_count["n"] == 1
    assert limiter.used == 1
    assert limiter.remaining() == 0
    reviews = list(out["results_df"]["groundedness_review"])
    assert reviews[0] == "Requires Human Review (Live LLM)"
    assert reviews[1] == "Requires Human Review (Demo Mode)"
