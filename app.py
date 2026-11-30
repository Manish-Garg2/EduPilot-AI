"""EduPilot AI — Main Streamlit Application Entry Point."""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from components.assessment_feedback import render_assessment_feedback
from components.chat_interface import render_chat_interface
from components.dashboard import render_faculty_insights, render_overview
from components.governance_and_settings import render_responsible_ai, render_settings
from components.knowledge_hub import render_knowledge_hub
from components.sidebar import render_sidebar
from config.settings import AppConfig, get_config
from database.db import DatabaseManager
from services.analytics_service import AnalyticsService
from services.assessment_service import AssessmentService
from services.document_processor import DocumentProcessor
from services.embedding_service import EmbeddingService
from services.evaluation_service import EvaluationService
from services.feedback_service import FeedbackService
from services.llm_service import LLMService
from services.rag_service import RAGService


st.set_page_config(
    page_title="EduPilot AI — Intelligent Academic Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css(css_path: Path) -> None:
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _init_runtime():
    """Initialise isolated session state, persisted non-secret config, and backend services."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"sess-{uuid.uuid4().hex[:12]}"

    if "app_config" not in st.session_state:
        cfg = get_config()
        db = DatabaseManager(cfg.db_path)
        saved = db.get_all_settings()
        for key in (
            "llm_provider",
            "gemini_model",
            "openai_model",
            "temperature",
            "embedding_model",
            "top_k",
            "chunk_size",
            "chunk_overlap",
            "relevance_threshold",
            "supported_file_types",
            "max_file_size_mb",
            "data_retention_days",
            "ai_disclosure_enabled",
            "human_review_reminder_enabled",
        ):
            if key in saved and hasattr(cfg, key):
                setattr(cfg, key, saved[key])
        st.session_state["app_config"] = cfg
    else:
        cfg = st.session_state["app_config"]
        db = DatabaseManager(cfg.db_path)

    analytics_service = AnalyticsService(db)
    # Seed clearly labelled synthetic demonstration telemetry once on initial setup
    if "demo_telemetry_seeded" not in st.session_state:
        analytics_service.seed_synthetic_demo_data()
        st.session_state["demo_telemetry_seeded"] = True

    embedding_service = EmbeddingService(model_name=cfg.embedding_model)
    doc_processor = DocumentProcessor(config=cfg, db=db, embedding_service=embedding_service)
    llm_service = LLMService(config=cfg)
    rag_service = RAGService(
        config=cfg,
        db=db,
        embedding_service=embedding_service,
        document_processor=doc_processor,
        llm_service=llm_service,
    )
    assessment_service = AssessmentService(config=cfg, llm_service=llm_service)
    feedback_service = FeedbackService(db=db)
    eval_service = EvaluationService(config=cfg, db=db, rag_service=rag_service)

    return (
        cfg,
        db,
        analytics_service,
        doc_processor,
        rag_service,
        assessment_service,
        feedback_service,
        eval_service,
    )


def main() -> None:
    (
        config,
        db,
        analytics_service,
        doc_processor,
        rag_service,
        assessment_service,
        feedback_service,
        eval_service,
    ) = _init_runtime()

    _load_css(config.assets_dir / "styles.css")
    doc_count = db.get_document_count()
    active_page = render_sidebar(config=config, doc_count=doc_count)

    if active_page == "Overview":
        render_overview(config=config, db=db, analytics=analytics_service)
    elif active_page == "AI Study Assistant":
        render_chat_interface(
            config=config,
            rag_service=rag_service,
            feedback_service=feedback_service,
            session_id=st.session_state["session_id"],
        )
    elif active_page == "University Knowledge Hub":
        render_knowledge_hub(
            config=config,
            db=db,
            doc_processor=doc_processor,
            rag_service=rag_service,
            eval_service=eval_service,
        )
    elif active_page == "Assessment Feedback":
        render_assessment_feedback(config=config, assessment_service=assessment_service)
    elif active_page == "Faculty Insights":
        render_faculty_insights(config=config, analytics=analytics_service)
    elif active_page == "Responsible AI":
        render_responsible_ai(config=config, db=db)
    elif active_page == "Settings":
        render_settings(config=config, db=db)


if __name__ == "__main__":
    main()
