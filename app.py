"""EduPilot AI — Main Streamlit Application Entry Point."""

from __future__ import annotations

import uuid
from pathlib import Path

import chromadb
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
from services.rate_limiter import get_session_rate_limiter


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


@st.cache_resource(show_spinner="Loading local embedding service...")
def get_cached_embedding_service(model_name: str) -> EmbeddingService:
    """Cache the SentenceTransformer wrapper across sessions and reruns."""
    return EmbeddingService(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_cached_chroma_client(chroma_dir_str: str) -> chromadb.api.ClientAPI:
    """Cache the shared thread-safe ChromaDB PersistentClient across reruns."""
    Path(chroma_dir_str).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=chroma_dir_str)


@st.cache_resource(show_spinner=False)
def _bootstrap_demo_resources(
    data_dir_str: str,
    uploads_dir_str: str,
    db_path_str: str,
    chroma_dir_str: str,
    sample_dir_str: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    public_demo_mode: bool,
) -> bool:
    """Idempotently seed synthetic analytics telemetry and sample PDFs once per runtime."""
    cfg = AppConfig(
        env_file=None,
        use_streamlit_secrets=False,
        data_dir=Path(data_dir_str),
        uploads_dir=Path(uploads_dir_str),
        db_path=Path(db_path_str),
        chroma_dir=Path(chroma_dir_str),
        sample_data_dir=Path(sample_dir_str),
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        public_demo_mode=public_demo_mode,
    )

    db = DatabaseManager(cfg.db_path, public_demo_mode=public_demo_mode)
    analytics = AnalyticsService(db)
    analytics.seed_synthetic_demo_data()

    if db.get_document_count() == 0:
        emb = get_cached_embedding_service(cfg.embedding_model)
        chroma_client = get_cached_chroma_client(str(cfg.chroma_dir))
        doc_proc = DocumentProcessor(
            config=cfg,
            db=db,
            embedding_service=emb,
            chroma_client=chroma_client,
        )
        doc_proc.ensure_sample_knowledge_base()
    return True


def _init_runtime():
    """Initialise isolated session state, cached shared resources, and backend services."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"sess-{uuid.uuid4().hex[:12]}"

    if "app_config" not in st.session_state:
        cfg = get_config()
        db = DatabaseManager(cfg.db_path, public_demo_mode=bool(cfg.public_demo_mode))
        if not cfg.public_demo_mode:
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
        db = DatabaseManager(cfg.db_path, public_demo_mode=bool(cfg.public_demo_mode))

    _bootstrap_demo_resources(
        data_dir_str=str(cfg.data_dir),
        uploads_dir_str=str(cfg.uploads_dir),
        db_path_str=str(cfg.db_path),
        chroma_dir_str=str(cfg.chroma_dir),
        sample_dir_str=str(cfg.sample_data_dir),
        embedding_model=str(cfg.embedding_model),
        chunk_size=int(cfg.chunk_size or 800),
        chunk_overlap=int(cfg.chunk_overlap or 120),
        public_demo_mode=bool(cfg.public_demo_mode),
    )

    analytics_service = AnalyticsService(db)
    embedding_service = get_cached_embedding_service(str(cfg.embedding_model))
    chroma_client = get_cached_chroma_client(str(cfg.chroma_dir))
    doc_processor = DocumentProcessor(
        config=cfg,
        db=db,
        embedding_service=embedding_service,
        chroma_client=chroma_client,
    )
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
    rate_limiter = get_session_rate_limiter(
        st.session_state,
        limit=int(cfg.session_llm_limit or 0),
    )

    return (
        cfg,
        db,
        analytics_service,
        doc_processor,
        rag_service,
        assessment_service,
        feedback_service,
        eval_service,
        rate_limiter,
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
        rate_limiter,
    ) = _init_runtime()

    _load_css(config.assets_dir / "styles.css")
    doc_count = db.get_document_count()
    active_page = render_sidebar(
        config=config,
        doc_count=doc_count,
        rate_limiter=rate_limiter,
    )

    if active_page == "Overview":
        render_overview(config=config, db=db, analytics=analytics_service)
    elif active_page == "AI Study Assistant":
        render_chat_interface(
            config=config,
            rag_service=rag_service,
            feedback_service=feedback_service,
            session_id=st.session_state["session_id"],
            rate_limiter=rate_limiter,
        )
    elif active_page == "University Knowledge Hub":
        render_knowledge_hub(
            config=config,
            db=db,
            doc_processor=doc_processor,
            rag_service=rag_service,
            eval_service=eval_service,
            rate_limiter=rate_limiter,
        )
    elif active_page == "Assessment Feedback":
        render_assessment_feedback(
            config=config,
            assessment_service=assessment_service,
            rate_limiter=rate_limiter,
        )
    elif active_page == "Faculty Insights":
        render_faculty_insights(config=config, analytics=analytics_service)
    elif active_page == "Responsible AI":
        render_responsible_ai(config=config, db=db)
    elif active_page == "Settings":
        render_settings(config=config, db=db)


if __name__ == "__main__":
    main()
