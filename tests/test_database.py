"""Unit and integration tests for SQLite database operations & analytics."""

from __future__ import annotations

import pytest

from database.db import DatabaseManager
from services.analytics_service import AnalyticsService
from services.feedback_service import FeedbackService


def test_schema_and_document_crud(tmp_path):
    db = DatabaseManager(tmp_path / "test.db")

    doc_id = db.insert_document(
        filename="policy.pdf",
        file_hash="abc123hash",
        file_type="pdf",
        file_size_bytes=2048,
        page_count=3,
        chunk_count=9,
        status="processed",
        is_sample=False,
    )
    assert doc_id > 0
    assert db.get_document_count() == 1

    fetched = db.get_document_by_hash("abc123hash")
    assert fetched is not None
    assert fetched["filename"] == "policy.pdf"

    db.update_document_status(doc_id, page_count=4, chunk_count=12, status="processed")
    updated = db.get_document_by_id(doc_id)
    assert updated["page_count"] == 4
    assert updated["chunk_count"] == 12

    assert db.delete_document(doc_id) is True
    assert db.get_document_count() == 0


def test_query_logging_and_feedback_foreign_key(tmp_path):
    db = DatabaseManager(tmp_path / "test.db")
    fb_service = FeedbackService(db)

    qid = db.insert_query_log(
        session_id="sess-test-1",
        query_text="What is the late penalty?",
        query_category="Policy & Regulations",
        topic="Late Submission Penalties",
        response_time=0.42,
        retrieval_count=3,
        top_similarity=0.78,
        supported_status="supported",
        cited_documents=["sample_academic_policy.pdf"],
    )
    assert qid > 0

    fb_id = fb_service.submit_feedback(qid, "helpful", "Clear citation.")
    assert fb_id > 0

    records = db.get_feedback_records()
    assert len(records) == 1
    assert records[0]["rating"] == "helpful"

    with pytest.raises(ValueError):
        fb_service.submit_feedback(qid, "invalid_rating")


def test_analytics_aggregation_and_csv_export(tmp_path):
    db = DatabaseManager(tmp_path / "test.db")
    analytics = AnalyticsService(db)

    seeded = analytics.seed_synthetic_demo_data(num_records=20)
    assert seeded == 20
    # Idempotent seeding
    assert analytics.seed_synthetic_demo_data(num_records=20) == 0

    insights = analytics.get_aggregated_insights(include_synthetic=True)
    assert insights["summary"]["total_queries"] == 20
    assert not insights["daily_df"].empty
    assert not insights["category_df"].empty

    csv_bytes = analytics.build_export_csv(insights)
    csv_text = csv_bytes.decode("utf-8")
    assert "Total Queries" in csv_text
    assert "Category Distribution" in csv_text
    # Ensure no private raw student query text is exported
    assert "[Synthetic Demo Query" not in csv_text
