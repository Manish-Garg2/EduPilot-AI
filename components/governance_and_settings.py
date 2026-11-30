"""Responsible AI & Governance and Settings & Configuration UI components."""

from __future__ import annotations

import streamlit as st

from config.settings import (
    AppConfig,
    INSTITUTIONAL_DISCLAIMER,
    SUPPORTED_EMBEDDING_MODELS,
    SUPPORTED_FILE_TYPES,
    SUPPORTED_MODELS,
    SUPPORTED_PROVIDERS,
)
from database.db import DatabaseManager
from services.llm_service import LLMService


RESPONSIBLE_AI_PRINCIPLES = [
    (
        "1. Accuracy & Evidence Grounding",
        "Institution-specific answers are constrained to retrieved knowledge base passages "
        "above a configurable cosine similarity threshold, with page-level source citations.",
    ),
    (
        "2. Transparency",
        "Responses clearly distinguish AI-generated explanations, retrieved institutional "
        "evidence, similarity scores (not factual confidence), and Demo Mode previews.",
    ),
    (
        "3. Privacy & Data Protection",
        "No user accounts, student IDs, or private faculty-exposed conversation logs are "
        "collected. Analytics are aggregated and anonymised.",
    ),
    (
        "4. Bias Awareness",
        "Retrieval rankings and generative outputs may reflect source omissions or language "
        "model biases; users are encouraged to consult primary university documentation.",
    ),
    (
        "5. Human Oversight",
        "High-impact decisions (appeals, special consideration, official grading, wellbeing "
        "triage) are explicitly escalated to authorised human university staff.",
    ),
    (
        "6. Academic Integrity",
        "The Assessment Feedback Assistant provides formative critique only—never predicting "
        "official grades or writing completed assignments for submission.",
    ),
    (
        "7. Accessibility",
        "Clean high-contrast typography, plain-language Simple Explanation mode, structured "
        "headings, and keyboard-accessible Streamlit controls support diverse learners.",
    ),
    (
        "8. Security",
        "Strict file type and size validation, SHA-256 deduplication, untrusted-data tagging "
        "for uploaded documents, parameterised SQLite queries, and zero API key persistence.",
    ),
]


def render_responsible_ai(config: AppConfig, db: DatabaseManager) -> None:
    """Render the Responsible AI Principles, Safeguards & Governance Configuration page."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>Responsible AI &amp; Governance</h1>
            <p>Core ethical principles, technical guardrails, and institutional governance
            parameters built into EduPilot AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        f"**Institutional & Portfolio Disclaimer:** {INSTITUTIONAL_DISCLAIMER}\n\n"
        "*Note: EduPilot AI is a demonstration platform and does not claim formal legal "
        "compliance certification or independent third-party Responsible AI accreditation.*"
    )

    st.subheader("Eight Responsible AI Principles")
    cols = st.columns(2)
    for idx, (title, desc) in enumerate(RESPONSIBLE_AI_PRINCIPLES):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="ep-card">
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("Implemented Technical Safeguards")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            """
            - **Document-Grounded Institutional Answers:** RAG threshold enforcement before answering policy questions.
            - **Insufficient-Evidence Fallback:** Explicit refusal when knowledge base evidence is missing.
            - **Prompt-Injection Isolation:** Uploaded documents wrapped inside `<evidence>` tags as untrusted data only.
            - **No Code Execution of Uploads:** Pure text extraction via PyMuPDF / python-docx; never executed.
            """
        )
    with s2:
        st.markdown(
            """
            - **Secret Protection:** API keys read exclusively from environment variables / `.env`; never stored in SQLite or logs.
            - **Upload Validation & Limits:** Extension whitelist, size cap, filename sanitisation, and SHA-256 deduplication.
            - **Clear AI & Demo Disclosures:** Visible badges distinguishing Live LLM, Demo Mode, and General Explanations.
            - **Human Escalation Guidance:** Direct reminder for academic appeals, grading, and support services.
            """
        )

    st.markdown("---")
    st.subheader("Governance Configuration")
    is_read_only = not config.can_modify_settings()
    if is_read_only:
        st.info("🔒 **Public Demo Mode (Read-Only):** Governance settings cannot be modified by public visitors.")

    with st.form("governance_config_form"):
        gc1, gc2 = st.columns(2)
        with gc1:
            selected_formats = st.multiselect(
                "Supported Document Formats",
                options=SUPPORTED_FILE_TYPES,
                default=config.supported_file_types,
                disabled=is_read_only,
            )
            max_size = st.number_input(
                "Maximum File Size (MB)",
                min_value=1,
                max_value=50,
                value=int(config.max_file_size_mb),
                disabled=is_read_only,
            )
            provider = st.selectbox(
                "Configured Model Provider",
                options=list(SUPPORTED_PROVIDERS.keys()),
                index=list(SUPPORTED_PROVIDERS.keys()).index(config.llm_provider),
                format_func=lambda k: SUPPORTED_PROVIDERS[k],
                disabled=is_read_only,
            )
        with gc2:
            threshold = st.slider(
                "Retrieval Similarity Threshold",
                min_value=0.0,
                max_value=0.9,
                value=float(config.relevance_threshold),
                step=0.05,
                disabled=is_read_only,
            )
            retention_days = st.number_input(
                "Telemetry Data Retention (Days)",
                min_value=7,
                max_value=365,
                value=int(config.data_retention_days),
                disabled=is_read_only,
            )
            ai_disclosure = st.checkbox(
                "Require Visible AI Disclosure Badges",
                value=config.ai_disclosure_enabled,
                disabled=is_read_only,
            )
            human_review = st.checkbox(
                "Display Human Review & Escalation Reminders",
                value=config.human_review_reminder_enabled,
                disabled=is_read_only,
            )

        if st.form_submit_button("Save Governance Settings", type="primary", disabled=is_read_only):
            if is_read_only:
                st.warning("Modifications are disabled in Public Demo Mode.")
            elif not selected_formats:
                st.error("At least one document format must remain enabled.")
            else:
                config.supported_file_types = selected_formats
                config.max_file_size_mb = int(max_size)
                config.llm_provider = provider
                config.relevance_threshold = float(threshold)
                config.data_retention_days = int(retention_days)
                config.ai_disclosure_enabled = ai_disclosure
                config.human_review_reminder_enabled = human_review

                db.set_setting("supported_file_types", selected_formats)
                db.set_setting("max_file_size_mb", int(max_size))
                db.set_setting("llm_provider", provider)
                db.set_setting("relevance_threshold", float(threshold))
                db.set_setting("data_retention_days", int(retention_days))
                db.set_setting("ai_disclosure_enabled", ai_disclosure)
                db.set_setting("human_review_reminder_enabled", human_review)
                st.success("Governance configuration updated for the active platform.")
                st.rerun()


def render_settings(config: AppConfig, db: DatabaseManager) -> None:
    """Render Settings & Configuration page (API keys strictly via environment variables)."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>Settings &amp; Configuration</h1>
            <p>Configure LLM providers, RAG chunking/retrieval parameters, and inspect local
            database and vector store health.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("API Key & Environment Security Status")
    st.info(
        "API keys are loaded **exclusively** from environment variables or your local `.env` file. "
        "EduPilot AI never stores API keys in SQLite, never logs keys, and never renders secret values in the UI."
    )

    k1, k2 = st.columns(2)
    with k1:
        gem_ok = config.is_provider_configured("gemini")
        st.markdown(
            f"""
            <div class="ep-card">
                <h4>Google Gemini (`GEMINI_API_KEY`)</h4>
                <p>Status: <strong>{'✅ Configured via Environment' if gem_ok else '⚠️ Not Configured (Demo Mode fallback)'}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        oai_ok = config.is_provider_configured("openai")
        st.markdown(
            f"""
            <div class="ep-card">
                <h4>OpenAI (`OPENAI_API_KEY`)</h4>
                <p>Status: <strong>{'✅ Configured via Environment' if oai_ok else '⚠️ Not Configured (Demo Mode fallback)'}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not config.public_demo_mode:
        if st.button("🔌 Test Active Provider Connection"):
            with st.spinner(f"Testing connection to {config.llm_provider} ({config.active_model})..."):
                ok, msg = LLMService(config).test_connection()
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

    st.markdown("---")
    st.subheader("Model & RAG Pipeline Configuration")
    is_read_only = not config.can_modify_settings()
    if is_read_only:
        st.info("🔒 **Public Demo Mode (Read-Only):** Runtime model/RAG settings and provider connection checks are locked for public visitors.")

    with st.form("runtime_settings_form"):
        c1, c2 = st.columns(2)
        with c1:
            provider = st.selectbox(
                "Active LLM Provider",
                options=list(SUPPORTED_PROVIDERS.keys()),
                index=list(SUPPORTED_PROVIDERS.keys()).index(config.llm_provider),
                format_func=lambda k: SUPPORTED_PROVIDERS[k],
                disabled=is_read_only,
            )
            gemini_model = st.selectbox(
                "Gemini Model",
                options=SUPPORTED_MODELS["gemini"],
                index=SUPPORTED_MODELS["gemini"].index(config.gemini_model)
                if config.gemini_model in SUPPORTED_MODELS["gemini"]
                else 0,
                disabled=is_read_only,
            )
            openai_model = st.selectbox(
                "OpenAI Model",
                options=SUPPORTED_MODELS["openai"],
                index=SUPPORTED_MODELS["openai"].index(config.openai_model)
                if config.openai_model in SUPPORTED_MODELS["openai"]
                else 0,
                disabled=is_read_only,
            )
            temperature = st.slider(
                "Generation Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(config.temperature),
                step=0.05,
                disabled=is_read_only,
            )

        with c2:
            embedding_model = st.selectbox(
                "Local Embedding Model (Sentence Transformers)",
                options=SUPPORTED_EMBEDDING_MODELS,
                index=SUPPORTED_EMBEDDING_MODELS.index(config.embedding_model)
                if config.embedding_model in SUPPORTED_EMBEDDING_MODELS
                else 0,
                disabled=is_read_only,
            )
            top_k = st.slider(
                "Retrieval Top-K Chunks",
                min_value=1,
                max_value=12,
                value=int(config.top_k),
                disabled=is_read_only,
            )
            chunk_size = st.number_input(
                "Chunk Size (approx. tokens)",
                min_value=200,
                max_value=2000,
                value=int(config.chunk_size),
                step=50,
                disabled=is_read_only,
            )
            chunk_overlap = st.number_input(
                "Chunk Overlap (approx. tokens)",
                min_value=0,
                max_value=400,
                value=int(config.chunk_overlap),
                step=20,
                disabled=is_read_only,
            )
            relevance_threshold = st.slider(
                "Relevance Threshold (Cosine Similarity)",
                min_value=0.0,
                max_value=0.9,
                value=float(config.relevance_threshold),
                step=0.05,
                disabled=is_read_only,
            )

        if st.form_submit_button("Apply Settings", type="primary", disabled=is_read_only):
            if is_read_only:
                st.warning("Settings cannot be modified in Public Demo Mode.")
            elif chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                config.llm_provider = provider
                config.gemini_model = gemini_model
                config.openai_model = openai_model
                config.temperature = float(temperature)
                config.embedding_model = embedding_model
                config.top_k = int(top_k)
                config.chunk_size = int(chunk_size)
                config.chunk_overlap = int(chunk_overlap)
                config.relevance_threshold = float(relevance_threshold)

                for k, v in {
                    "llm_provider": provider,
                    "gemini_model": gemini_model,
                    "openai_model": openai_model,
                    "temperature": float(temperature),
                    "embedding_model": embedding_model,
                    "top_k": int(top_k),
                    "chunk_size": int(chunk_size),
                    "chunk_overlap": int(chunk_overlap),
                    "relevance_threshold": float(relevance_threshold),
                }.items():
                    db.set_setting(k, v)

                st.success("Runtime settings saved.")
                st.rerun()

    st.markdown("---")
    st.subheader("System, Database & Storage Diagnostics")
    doc_count = db.get_document_count()
    query_count = len(db.get_query_logs(include_synthetic=True))
    db_size_kb = round(config.db_path.stat().st_size / 1024.0, 1) if config.db_path.exists() else 0.0

    d1, d2, d3 = st.columns(3)
    d1.metric("SQLite Database", f"{db_size_kb} KB", delta=f"{query_count} logged queries")
    d2.metric("Indexed Documents", doc_count)
    d3.metric("App Version", config.app_version)

    st.caption(
        f"SQLite Path: `{config.db_path.name}` · ChromaDB Directory: `{config.chroma_dir.name}` · "
        f"Uploads Directory: `{config.uploads_dir.name}`"
    )
