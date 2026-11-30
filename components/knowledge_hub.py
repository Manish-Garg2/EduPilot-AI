"""University Knowledge Hub & RAG Evaluation Suite component."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config.settings import AppConfig
from database.db import DatabaseManager
from services.document_processor import DocumentProcessor
from services.evaluation_service import EvaluationService
from services.rag_service import RAGService
from services.rate_limiter import SessionRateLimiter


def render_knowledge_hub(
    config: AppConfig,
    db: DatabaseManager,
    doc_processor: DocumentProcessor,
    rag_service: RAGService,
    eval_service: EvaluationService,
    rate_limiter: Optional[SessionRateLimiter] = None,
) -> None:
    """Render the Knowledge Hub document management and RAG evaluation interface."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>University Knowledge Hub</h1>
            <p>Core RAG ingestion pipeline: upload institutional documents, inspect vector indexing
            metadata, test semantic retrieval, and run the RAG evaluation benchmark.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if config.public_demo_mode:
        st.info(
            "🔒 **Public Demo Mode (Read-Only):** Public document uploads, deletion, and "
            "reprocessing are disabled to protect shared demonstration storage. All synthetic "
            "university policy documents remain searchable."
        )

    tab_docs, tab_eval, tab_retrieve = st.tabs(
        ["📄 Document Library & Ingestion", "🧪 RAG Evaluation Suite", "🔍 Retrieval Inspector"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Document Library & Ingestion
    # ------------------------------------------------------------------
    with tab_docs:
        left_col, right_col = st.columns([1.45, 1])

        with left_col:
            st.subheader("Upload Institutional Documents")
            if not config.can_upload_documents():
                st.warning(
                    "Document uploads are disabled in **Public Demo Mode**. "
                    "Clone and run EduPilot AI locally to upload your own PDF, DOCX, TXT, or MD files."
                )
            else:
                uploaded_files = st.file_uploader(
                    f"Supported formats: {', '.join(t.upper() for t in config.supported_file_types)} "
                    f"(Max {config.max_file_size_mb} MB per file)",
                    type=config.supported_file_types,
                    accept_multiple_files=True,
                    key="kh_uploader",
                )
                if uploaded_files:
                    if st.button("Ingest Uploaded Files", type="primary"):
                        for up in uploaded_files:
                            raw = up.getvalue()
                            with st.spinner(f"Processing '{up.name}'..."):
                                res = doc_processor.ingest_bytes(
                                    filename=up.name,
                                    raw_bytes=raw,
                                    is_sample=False,
                                    chunk_size=config.chunk_size,
                                    chunk_overlap=config.chunk_overlap,
                                )
                            if res.success:
                                st.success(res.message)
                            elif res.is_duplicate:
                                st.warning(res.message)
                            else:
                                st.error(res.message)
                        st.rerun()

        with right_col:
            st.subheader("Sample Demonstration Knowledge Base")
            st.markdown(
                """
                <div class="ep-card">
                    <h4>Fictional University Policies (Synthetic Data)</h4>
                    <p>Load three synthetic demonstration PDFs for <em>Northbridge Metropolitan
                    University</em> (Academic Policy, Assessment Guidelines, and Student Support FAQ)
                    to test citation-backed RAG immediately.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("📥 Load Sample Knowledge Base", use_container_width=True):
                with st.spinner("Verifying & indexing synthetic sample PDFs..."):
                    results = doc_processor.ensure_sample_knowledge_base()
                successes = sum(1 for r in results if r.success)
                dupes = sum(1 for r in results if r.is_duplicate)
                st.info(f"Sample load complete: {successes} newly ingested, {dupes} already indexed.")
                st.rerun()

        st.markdown("---")
        st.subheader("Indexed Knowledge Base Documents")

        search_term = st.text_input(
            "Search documents by filename, format, or status",
            placeholder="e.g., policy, pdf, processed...",
            key="kh_search",
        )
        docs = db.list_documents(search_query=search_term)

        if not docs:
            st.info(
                "No documents match your filter or the knowledge base is empty. "
                "Upload a document or click **Load Sample Knowledge Base** above."
            )
        else:
            is_locked = not config.can_delete_documents()
            for d in docs:
                doc_id = int(d["id"])
                size_kb = round(int(d["file_size_bytes"]) / 1024.0, 1)
                sample_label = "Synthetic Sample" if d.get("is_sample") else "User Upload"
                status = d["status"]

                with st.container(border=True):
                    c_info, c_meta, c_actions = st.columns([2.4, 2.0, 1.3])
                    with c_info:
                        st.markdown(f"**{d['filename']}** · `{d['file_type'].upper()}` · *{sample_label}*")
                        st.caption(f"Ingested: {d['upload_timestamp']} · Hash: `{d['file_hash'][:12]}...`")
                        if d.get("error_message"):
                            st.error(f"Processing error: {d['error_message']}")
                    with c_meta:
                        st.markdown(
                            f"Status: **`{status}`** · Pages: **{d['page_count']}** · "
                            f"Chunks: **{d['chunk_count']}** · Size: **{size_kb} KB**"
                        )
                    with c_actions:
                        b1, b2 = st.columns(2)
                        with b1:
                            if st.button(
                                "🔄",
                                key=f"reproc_{doc_id}",
                                help="Disabled in Public Demo Mode" if is_locked else "Reprocess with current chunk settings",
                                disabled=is_locked,
                                use_container_width=True,
                            ):
                                with st.spinner(f"Reprocessing {d['filename']}..."):
                                    r = doc_processor.reprocess_document(
                                        doc_id,
                                        chunk_size=config.chunk_size,
                                        chunk_overlap=config.chunk_overlap,
                                    )
                                if r.success:
                                    st.success(r.message)
                                else:
                                    st.error(r.message)
                                st.rerun()
                        with b2:
                            if st.button(
                                "🗑️",
                                key=f"del_{doc_id}",
                                help="Disabled in Public Demo Mode" if is_locked else "Delete document and vector embeddings",
                                disabled=is_locked,
                                use_container_width=True,
                            ):
                                ok, msg = doc_processor.delete_document(doc_id)
                                if ok:
                                    st.success(msg)
                                else:
                                    st.error(msg)
                                st.rerun()

    # ------------------------------------------------------------------
    # TAB 2: RAG Evaluation Suite
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("RAG Benchmark & Quality Evaluation")
        st.markdown(
            "Evaluate retrieval accuracy, context keyword coverage, page-level citation "
            "presence, unsupported-question fallback handling, and response latency across "
            "32 curated benchmark test cases."
        )

        test_cases = eval_service.load_test_cases()
        categories = sorted({tc["category"] for tc in test_cases}) if test_cases else []

        ec1, ec2, ec3 = st.columns([1.8, 1.2, 1.4])
        with ec1:
            selected_cats = st.multiselect(
                "Filter Test Categories",
                options=categories,
                default=categories,
                key="eval_cats",
            )
        with ec2:
            filtered_cases = [c for c in test_cases if c["category"] in selected_cats]
            st.metric("Test Cases Loaded", len(filtered_cases))
        with ec3:
            st.markdown("<div style='padding-top:1.35rem;'></div>", unsafe_allow_html=True)
            run_eval_btn = st.button("▶️ Run RAG Evaluation", type="primary", use_container_width=True)

        if config.is_provider_configured() and config.public_demo_mode:
            st.caption(
                "🛡️ Public Demo Mode runs the multi-case benchmark in local Retrieval & Fallback Mode "
                "(no live Gemini calls) to protect demonstration API quota."
            )

        if db.get_document_count() == 0:
            st.warning(
                "No documents are currently indexed. Load the **Sample Knowledge Base** in Tab 1 "
                "before running the evaluation suite so expected policy documents can be retrieved."
            )

        if run_eval_btn:
            if not filtered_cases:
                st.warning("Select at least one test category.")
            else:
                allow_live = True
                if config.is_provider_configured():
                    if config.public_demo_mode:
                        allow_live = False
                    elif rate_limiter is not None and not rate_limiter.can_make_request(len(filtered_cases)):
                        allow_live = False
                        st.warning(
                            f"Remaining per-session live quota ({rate_limiter.remaining()}) is lower than "
                            f"{len(filtered_cases)} evaluation cases. Running in local Retrieval & Fallback Mode."
                        )

                progress_bar = st.progress(0, text="Running RAG evaluation cases...")

                def _on_progress(done: int, total: int) -> None:
                    progress_bar.progress(done / total, text=f"Evaluated {done}/{total} test cases")

                eval_output = eval_service.run_evaluation(
                    test_cases=filtered_cases,
                    progress_callback=_on_progress,
                    persist_results=config.can_persist_telemetry(),
                    allow_live_llm=allow_live,
                    rate_limiter=rate_limiter if allow_live else None,
                )

                st.session_state["last_eval_output"] = eval_output
                progress_bar.empty()

        eval_output = st.session_state.get("last_eval_output")
        if eval_output:
            s = eval_output["summary"]
            df = eval_output["results_df"]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Retrieval Pass Rate", f"{s['retrieval_pass_rate']}%")
            m2.metric("Avg Context Coverage", f"{s['avg_context_coverage']}%")
            m3.metric("Citation Pass Rate", f"{s['citation_pass_rate']}%")
            m4.metric("Unsupported Handling", f"{s['unsupported_pass_rate']}%")
            m5.metric("Avg Latency", f"{s['avg_latency_sec']} s")

            st.info(
                "**Evaluation Methodology Note:** Groundedness is explicitly flagged as "
                "`Requires Human Review` rather than fabricated as an automated numeric truthfulness score."
            )

            st.dataframe(df, use_container_width=True, hide_index=True)

            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Evaluation Results CSV",
                data=csv_data,
                file_name=f"edupilot_rag_evaluation_{s['run_id']}.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 3: Retrieval Inspector
    # ------------------------------------------------------------------
    with tab_retrieve:
        st.subheader("Semantic Retrieval Inspector")
        st.caption(
            "Test raw ChromaDB vector retrieval and cosine similarity scores independently of LLM generation."
        )
        inspect_q = st.text_input(
            "Probe Query",
            placeholder="e.g., What is the late submission penalty per day?",
            key="inspector_q",
        )
        if st.button("Inspect Retrieved Chunks") and inspect_q.strip():
            chunks, top_sim = rag_service.retrieve(inspect_q.strip())
            st.write(
                f"**Top Similarity Score:** `{top_sim:.4f}` | **Threshold:** `{config.relevance_threshold:.2f}` | "
                f"**Chunks Above Threshold:** `{len(chunks)}`"
            )
            if not chunks:
                st.warning("No chunks exceeded the configured relevance threshold.")
            for c in chunks:
                with st.expander(
                    f"{c.document_name} — Page {c.page_number} (Similarity: {c.similarity_score:.4f})"
                ):
                    st.write(c.text)
