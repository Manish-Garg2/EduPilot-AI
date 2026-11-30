"""Tests for document validation, extraction, chunking, deduplication, and ChromaDB indexing."""

from __future__ import annotations

from docx import Document as DocxDocument

from config.settings import AppConfig
from database.db import DatabaseManager
from scripts.generate_sample_pdfs import generate_all_sample_pdfs
from services.document_processor import (
    DocumentProcessor,
    clean_text,
    compute_sha256,
    estimate_tokens,
    sanitize_filename,
)
from services.embedding_service import EmbeddingService


def _make_test_config(tmp_path) -> AppConfig:
    cfg = AppConfig(
        env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "test.db",
        evaluation_dir=tmp_path / "eval",
    )
    cfg.ensure_directories()
    return cfg


def test_text_cleaning_and_token_estimation():
    raw = "Hello   world\x00!\r\n\r\n\r\n   Second   paragraph.\t"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "Hello world !\n\nSecond paragraph." == cleaned
    assert estimate_tokens("one two three four") >= 4


def test_upload_validation_and_sanitisation(tmp_path):
    cfg = _make_test_config(tmp_path)
    db = DatabaseManager(cfg.db_path)
    proc = DocumentProcessor(cfg, db, EmbeddingService(cfg.embedding_model))

    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"

    ok_bad_ext, msg_ext, _ = proc.validate_upload("malware.exe", b"abc")
    assert not ok_bad_ext
    assert "Unsupported file type" in msg_ext

    ok_empty, _, _ = proc.validate_upload("empty.txt", b"")
    assert not ok_empty

    oversized = b"x" * (cfg.max_file_size_bytes + 10)
    ok_size, msg_size, _ = proc.validate_upload("huge.txt", oversized)
    assert not ok_size
    assert "maximum allowed size" in msg_size


def test_pdf_docx_md_ingestion_dedup_reprocess_and_delete(tmp_path):
    cfg = _make_test_config(tmp_path)
    db = DatabaseManager(cfg.db_path)
    emb = EmbeddingService(cfg.embedding_model)
    proc = DocumentProcessor(cfg, db, emb)

    # 1. Generate and ingest sample PDF
    pdfs = generate_all_sample_pdfs(cfg.sample_data_dir)
    pdf_bytes = pdfs[0].read_bytes()
    res1 = proc.ingest_bytes(pdfs[0].name, pdf_bytes, is_sample=True, chunk_size=300, chunk_overlap=50)
    assert res1.success is True
    assert res1.page_count == 4
    assert res1.chunk_count >= 4

    # 2. Duplicate detection via SHA-256
    res_dup = proc.ingest_bytes("copy_of_policy.pdf", pdf_bytes)
    assert res_dup.success is False
    assert res_dup.is_duplicate is True
    assert compute_sha256(pdf_bytes) == db.get_document_by_id(res1.document_id)["file_hash"]

    # 3. DOCX extraction & ingestion
    docx_path = tmp_path / "syllabus.docx"
    d = DocxDocument()
    d.add_paragraph("Week 1 covers Linear Algebra and Matrix Multiplication.")
    d.add_paragraph("Assessment 1 is due Friday Week 5 at 17:00.")
    d.save(str(docx_path))
    res_docx = proc.ingest_bytes("syllabus.docx", docx_path.read_bytes())
    assert res_docx.success is True
    assert res_docx.chunk_count >= 1

    # 4. Markdown extraction & ingestion
    md_bytes = b"# Course Notes\n\nGradient descent minimizes a differentiable loss function."
    res_md = proc.ingest_bytes("notes.md", md_bytes)
    assert res_md.success is True

    # 5. Reprocess PDF with updated chunk size
    reproc = proc.reprocess_document(res1.document_id, chunk_size=200, chunk_overlap=40)
    assert reproc.success is True
    assert reproc.chunk_count >= res1.chunk_count

    # 6. Delete document & vectors
    deleted, _ = proc.delete_document(res1.document_id)
    assert deleted is True
    assert db.get_document_by_id(res1.document_id) is None
    collection = proc.get_collection()
    remaining = collection.get(where={"document_id": res1.document_id})
    assert len(remaining["ids"]) == 0
