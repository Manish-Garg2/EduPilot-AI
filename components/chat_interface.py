"""Conversational AI Study Assistant interface component."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config.settings import AppConfig, INSTITUTIONAL_DISCLAIMER
from services.feedback_service import FeedbackService
from services.rag_service import RAGService
from services.rate_limiter import SessionRateLimiter


SUGGESTED_QUESTIONS = [
    ("Explain a concept in simple language", "Explain gradient descent and learning rate in simple language with a clear analogy."),
    ("Summarise an uploaded document", "Summarise the key late submission and short extension rules from the uploaded academic policy."),
    ("Understand assessment requirements", "Help me understand the word count tolerance rule and referencing requirements in the assessment guidelines."),
    ("Explain a university policy", "Explain the university's generative AI disclosure rule and plagiarism policy."),
    ("Create revision questions", "Create revision questions and key takeaways from the uploaded assessment guidelines."),
    ("Explain a difficult topic with an example", "Explain Bayes' theorem with a concrete step-by-step university example."),
]


def render_chat_interface(
    config: AppConfig,
    rag_service: RAGService,
    feedback_service: FeedbackService,
    session_id: str,
    rate_limiter: Optional[SessionRateLimiter] = None,
) -> None:
    """Render the conversational AI Study Assistant page."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>AI Study Assistant</h1>
            <p>Evidence-grounded university policy answers, concept explanations, and revision
            support with transparent document citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "feedback_given" not in st.session_state:
        st.session_state["feedback_given"] = {}
    if "copy_visible" not in st.session_state:
        st.session_state["copy_visible"] = {}

    # Top controls row
    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.5, 1])
    with ctrl1:
        response_mode = st.radio(
            "Response Mode",
            options=["Simple Explanation", "Detailed Learning", "Exam Preparation"],
            index=1,
            horizontal=True,
            key="assistant_mode",
        )
    with ctrl2:
        mode_badge = "Live LLM" if config.is_provider_configured() else "Demo Mode (No API Key)"
        st.markdown(
            f"<div style='padding-top:1.55rem;'>"
            f"<span class='ep-badge ep-badge-blue'>{config.active_model}</span> "
            f"<span class='ep-badge ep-badge-slate'>{mode_badge}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with ctrl3:
        st.markdown("<div style='padding-top:1.25rem;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.session_state["feedback_given"] = {}
            st.session_state["copy_visible"] = {}
            st.rerun()

    # Suggested questions
    with st.expander("💡 Suggested Example Questions", expanded=len(st.session_state["chat_messages"]) == 0):
        cols = st.columns(3)
        queued_prompt = None
        for idx, (label, prompt_text) in enumerate(SUGGESTED_QUESTIONS):
            with cols[idx % 3]:
                if st.button(label, key=f"suggested_q_{idx}", use_container_width=True):
                    queued_prompt = prompt_text

    # Render existing conversation history
    for idx, msg in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                # AI disclosure & status badges
                status = msg.get("supported_status", "supported")
                status_badge = {
                    "supported": '<span class="ep-badge ep-badge-teal">Evidence Grounded</span>',
                    "general_explanation": '<span class="ep-badge ep-badge-blue">General Academic Explanation</span>',
                    "insufficient_evidence": '<span class="ep-badge ep-badge-amber">Insufficient Evidence Fallback</span>',
                }.get(status, "")
                if msg.get("error"):
                    demo_tag = '<span class="ep-badge ep-badge-amber">Live API Error</span>'
                elif msg.get("is_demo_mode"):
                    demo_tag = '<span class="ep-badge ep-badge-slate">Demo Mode Preview</span>'
                else:
                    demo_tag = '<span class="ep-badge ep-badge-slate">AI-Generated Response</span>'
                st.markdown(
                    f"{status_badge} {demo_tag} "
                    f"<span style='font-size:0.76rem; color:#64748B;'>· Mode: {msg.get('response_mode', '')} · "
                    f"{msg.get('response_time', 0.0):.2f}s</span>",
                    unsafe_allow_html=True,
                )

            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                # Retrieved Sources Expander
                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"📄 Retrieved Evidence Sources ({len(sources)})", expanded=False):
                        for s_idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"""
                                <div class="ep-source-box">
                                    <strong>Source {s_idx}: {src['document_name']}</strong> ·
                                    <code>Page {src['page_number']}</code> ·
                                    <span title="Cosine similarity between query and passage embedding; not a factual confidence guarantee.">
                                        Retrieval Similarity Score: <strong>{src['similarity_score']:.3f}</strong>
                                        <em>(embedding similarity, not factual confidence)</em>
                                    </span>
                                    <div style="margin-top:0.4rem; color:#334155;">{src['text']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                # Action bar: Copy + Helpful / Unhelpful Feedback
                a1, a2, a3, a4 = st.columns([1.1, 1.0, 1.0, 2.9])
                with a1:
                    if st.button("📋 Copy", key=f"copy_btn_{idx}", use_container_width=True):
                        st.session_state["copy_visible"][idx] = not st.session_state["copy_visible"].get(idx, False)

                query_id = msg.get("query_id")
                rated = st.session_state["feedback_given"].get(idx)
                can_rate = rated is None and (query_id is not None or config.public_demo_mode)
                with a2:
                    if st.button(
                        "👍 Helpful" if rated != "helpful" else "👍 Helpful ✓",
                        key=f"fb_up_{idx}",
                        disabled=not can_rate,
                        use_container_width=True,
                    ):
                        if not config.public_demo_mode and query_id is not None:
                            feedback_service.submit_feedback(query_id=query_id, rating="helpful")
                        st.session_state["feedback_given"][idx] = "helpful"
                        st.rerun()
                with a3:
                    if st.button(
                        "👎 Unhelpful" if rated != "unhelpful" else "👎 Unhelpful ✓",
                        key=f"fb_down_{idx}",
                        disabled=not can_rate,
                        use_container_width=True,
                    ):
                        if not config.public_demo_mode and query_id is not None:
                            feedback_service.submit_feedback(query_id=query_id, rating="unhelpful")
                        st.session_state["feedback_given"][idx] = "unhelpful"
                        st.rerun()
                with a4:
                    if rated:
                        scope_note = " (demo session only)" if config.public_demo_mode else ""
                        st.caption(f"Feedback recorded ({rated}){scope_note}. Thank you.")

                if st.session_state["copy_visible"].get(idx):
                    st.caption("Copyable response text (use top-right copy icon):")
                    st.code(msg["content"], language="markdown")

    # Chat input
    user_input = st.chat_input("Ask an academic concept question or query uploaded university policies...")
    active_prompt = queued_prompt or user_input

    if active_prompt:
        if (
            config.is_provider_configured()
            and rate_limiter is not None
            and not rate_limiter.can_make_request()
        ):
            st.warning(rate_limiter.limit_message())
        else:
            st.session_state["chat_messages"].append({"role": "user", "content": active_prompt})

            with st.spinner("Retrieving evidence and generating response..."):
                try:
                    history_for_llm = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["chat_messages"][:-1]
                    ]
                    rag_result = rag_service.answer_question(
                        query=active_prompt,
                        session_id=session_id,
                        response_mode=response_mode,
                        history=history_for_llm,
                        log_query=config.can_persist_telemetry(),
                    )
                    if (
                        rate_limiter is not None
                        and not rag_result.is_demo_mode
                        and rag_result.supported_status != "insufficient_evidence"
                    ):
                        rate_limiter.consume(1)
                    serialized_sources = [
                        {
                            "document_name": s.document_name,
                            "page_number": s.page_number,
                            "text": s.text,
                            "similarity_score": s.similarity_score,
                        }
                        for s in rag_result.sources
                    ]
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": rag_result.answer,
                            "sources": serialized_sources,
                            "query_id": rag_result.query_id,
                            "supported_status": rag_result.supported_status,
                            "response_mode": response_mode,
                            "response_time": rag_result.response_time,
                            "is_demo_mode": rag_result.is_demo_mode,
                            "error": rag_result.error,
                        }
                    )
                except Exception as exc:
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": f"⚠️ Unable to process your request safely: {exc}",
                            "sources": [],
                            "query_id": None,
                            "supported_status": "insufficient_evidence",
                            "response_mode": response_mode,
                            "response_time": 0.0,
                            "is_demo_mode": True,
                        }
                    )
            st.rerun()

    st.markdown(
        f'<div class="ep-disclaimer">{INSTITUTIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )
