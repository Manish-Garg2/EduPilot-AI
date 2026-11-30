"""Assessment Feedback Assistant UI component."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config.settings import AppConfig
from services.assessment_service import AssessmentService
from services.rate_limiter import SessionRateLimiter


SAMPLE_INSTRUCTIONS = (
    "Write a 1,500-word analytical essay evaluating the strategic benefits and governance risks "
    "of adopting generative AI assistants in university student support services. Support your "
    "argument with peer-reviewed literature and address privacy, accuracy, and academic integrity."
)

SAMPLE_RUBRIC = (
    "1. Thesis Clarity & Scope Alignment (20%): Clear research argument directly addressing both benefits and risks.\n"
    "2. Evidence & Critical Analysis (35%): Integration of peer-reviewed evidence and balanced counter-arguments.\n"
    "3. Responsible AI & Governance Depth (25%): Specific discussion of privacy, grounding/hallucinations, and academic integrity.\n"
    "4. Academic Structure & Referencing (20%): Coherent paragraph flow, formal tone, and accurate APA 7th citations."
)

SAMPLE_DRAFT = (
    "Universities are increasingly exploring generative AI chatbots to help students navigate "
    "complex course handbooks and administrative policies. A major benefit is 24/7 availability "
    "for routine queries, which may reduce repetitive administrative questions for academic staff. "
    "However, standard language models can hallucinate institutional rules or cite non-existent "
    "deadlines if they are not grounded in verified university documents.\n\n"
    "To manage this risk, retrieval-augmented generation architectures connect the assistant to "
    "approved policy documents so answers include verifiable citations. At the same time, student "
    "privacy must be protected by avoiding unnecessary storage of personally identifiable data. "
    "Further work is needed to examine how academic integrity guidelines should be communicated "
    "clearly across different faculties."
)


def render_assessment_feedback(
    config: AppConfig,
    assessment_service: AssessmentService,
    rate_limiter: Optional[SessionRateLimiter] = None,
) -> None:
    """Render the formative Assessment Feedback Assistant page."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>Assessment Feedback Assistant</h1>
            <p>Formative draft analysis mapped against your assignment instructions and marking
            rubric. Built to support revision — never to predict grades or write submissions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Formative Guidance Only:** This module does **not** predict official marks, fabricate "
        "rubric criteria, or generate completed assignments for submission. All feedback requires "
        "human academic judgement."
    )

    if st.button("📋 Load Sample Draft & Rubric for Demonstration"):
        st.session_state["af_course"] = "INFO304 — Enterprise AI & Governance"
        st.session_state["af_instructions"] = SAMPLE_INSTRUCTIONS
        st.session_state["af_rubric"] = SAMPLE_RUBRIC
        st.session_state["af_draft"] = SAMPLE_DRAFT
        st.rerun()

    col1, col2 = st.columns([1, 1.15])

    with col1:
        course_name = st.text_input(
            "Course / Subject Name (Optional)",
            placeholder="e.g., COMP201 Data Science Foundations",
            key="af_course",
        )
        instructions = st.text_area(
            "Assignment Instructions",
            height=130,
            placeholder="Paste the official assignment brief or prompt...",
            key="af_instructions",
        )
        rubric = st.text_area(
            "Assessment Rubric Criteria",
            height=150,
            placeholder="Paste rubric criteria (one criterion per line)...",
            key="af_rubric",
        )

    with col2:
        draft_text = st.text_area(
            "Student Draft Submission",
            height=360,
            placeholder="Paste your draft paragraphs here for formative review...",
            key="af_draft",
        )

    if st.button("✨ Generate Formative Feedback", type="primary"):
        if (
            config.is_provider_configured()
            and rate_limiter is not None
            and not rate_limiter.can_make_request()
        ):
            st.warning(rate_limiter.limit_message())
        else:
            with st.spinner("Evaluating draft alignment against supplied rubric criteria..."):
                try:
                    result = assessment_service.evaluate_draft(
                        instructions=instructions,
                        rubric=rubric,
                        draft_text=draft_text,
                        course_name=course_name,
                    )
                    if rate_limiter is not None and not result.is_demo_mode:
                        rate_limiter.consume(1)
                    st.session_state["af_last_result"] = result
                except ValueError as err:
                    st.error(str(err))
                except Exception as exc:
                    st.error(f"Unexpected error during formative review: {exc}")

    last_res = st.session_state.get("af_last_result")
    if last_res:
        st.markdown("---")
        mode_tag = "Demo Mode Preview" if last_res.is_demo_mode else f"Live LLM ({last_res.model})"
        st.markdown(
            f"### Structured Formative Feedback Report &nbsp; "
            f"<span class='ep-badge ep-badge-blue'>{mode_tag}</span> &nbsp; "
            f"<span class='ep-badge ep-badge-slate'>{last_res.word_count} words analysed</span>",
            unsafe_allow_html=True,
        )
        st.markdown(last_res.report_markdown)
        st.download_button(
            "📥 Download Feedback Report (Markdown)",
            data=last_res.report_markdown.encode("utf-8"),
            file_name="edupilot_formative_feedback.md",
            mime="text/markdown",
        )
