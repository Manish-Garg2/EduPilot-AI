"""Overview Landing Dashboard & Faculty Insights Analytics Dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import streamlit as st

from components import charts
from config.settings import AppConfig, INSTITUTIONAL_DISCLAIMER
from database.db import DatabaseManager
from services.analytics_service import AnalyticsService


def render_overview(
    config: AppConfig,
    db: DatabaseManager,
    analytics: AnalyticsService,
) -> None:
    """Render the executive Overview landing page."""
    st.markdown(
        f"""
        <div class="ep-page-header">
            <h1>Welcome to {config.app_name}</h1>
            <p>{config.app_tagline} — An evidence-grounded academic support, formative feedback,
            and institutional query analytics platform (Portfolio &amp; Demonstration Edition).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not config.is_provider_configured():
        st.info(
            "**Demo Mode Active:** No live `GEMINI_API_KEY` or `OPENAI_API_KEY` is configured in `.env`. "
            "Vector retrieval, PDF ingestion, SQLite analytics, and RAG evaluation run live locally; "
            "AI synthesis previews are clearly labelled as Demo Mode. Configure a key in **Settings** "
            "instructions to enable live LLM generation."
        )

    metrics = analytics.get_overview_metrics(
        active_session_count=1 if "session_id" in st.session_state else 0
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="ep-kpi-card">
                <div class="ep-kpi-label">Uploaded Documents</div>
                <div class="ep-kpi-value">{metrics['uploaded_documents']}</div>
                <div class="ep-kpi-sub">Indexed in ChromaDB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="ep-kpi-card">
                <div class="ep-kpi-label">Total Questions Logged</div>
                <div class="ep-kpi-value">{metrics['total_questions']}</div>
                <div class="ep-kpi-sub">{metrics['live_questions']} live · {metrics['synthetic_questions']} demo sample</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="ep-kpi-card">
                <div class="ep-kpi-label">Active Sessions</div>
                <div class="ep-kpi-value">{metrics['active_sessions']}</div>
                <div class="ep-kpi-sub">Isolated session memory</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        fb_label = (
            "Demo + Live Feedback"
            if metrics["has_synthetic_data"]
            else "Application Feedback"
        )
        st.markdown(
            f"""
            <div class="ep-kpi-card">
                <div class="ep-kpi-label">Helpful Feedback Rate</div>
                <div class="ep-kpi-value">{metrics['feedback_helpful_pct']}%</div>
                <div class="ep-kpi-sub">{fb_label} ({metrics['feedback_total']} ratings)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Quick Actions & Platform Modules
    left, right = st.columns([1.45, 1])

    with left:
        st.subheader("Core Platform Capabilities")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                <div class="ep-card">
                    <span class="ep-badge ep-badge-blue">Module 1</span>
                    <h4 style="margin-top:0.45rem;">AI Study Assistant</h4>
                    <p>Conversational academic support across Simple, Detailed, and Exam Prep modes
                    with page-level document citations and insufficient-evidence safeguards.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open AI Study Assistant →", key="qa_assistant", use_container_width=True):
                st.session_state["nav_page"] = "AI Study Assistant"
                st.rerun()

            st.markdown(
                """
                <div class="ep-card" style="margin-top:0.75rem;">
                    <span class="ep-badge ep-badge-teal">Module 3</span>
                    <h4 style="margin-top:0.45rem;">Assessment Feedback</h4>
                    <p>Criterion-wise formative draft evaluation against assignment instructions and
                    rubrics without grade prediction or automated assignment writing.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Assessment Feedback →", key="qa_assessment", use_container_width=True):
                st.session_state["nav_page"] = "Assessment Feedback"
                st.rerun()

        with c2:
            st.markdown(
                """
                <div class="ep-card">
                    <span class="ep-badge ep-badge-blue">Module 2</span>
                    <h4 style="margin-top:0.45rem;">University Knowledge Hub</h4>
                    <p>PDF, DOCX, TXT, and Markdown ingestion with SHA-256 deduplication,
                    Sentence Transformer embeddings, ChromaDB retrieval, and RAG benchmarking.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Knowledge Hub →", key="qa_hub", use_container_width=True):
                st.session_state["nav_page"] = "University Knowledge Hub"
                st.rerun()

            st.markdown(
                """
                <div class="ep-card" style="margin-top:0.75rem;">
                    <span class="ep-badge ep-badge-teal">Module 4</span>
                    <h4 style="margin-top:0.45rem;">Faculty Insights</h4>
                    <p>Privacy-conscious query analytics highlighting recurring student support
                    needs, document retrieval usage, and unsupported question gaps.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Faculty Insights →", key="qa_insights", use_container_width=True):
                st.session_state["nav_page"] = "Faculty Insights"
                st.rerun()

    with right:
        st.subheader("Recent Knowledge & Query Activity")
        docs = db.list_documents()[:4]
        if docs:
            st.markdown("**Recently Indexed Documents**")
            for d in docs:
                tag = "Sample" if d.get("is_sample") else "Uploaded"
                st.markdown(
                    f"- **{d['filename']}** · `{d['status']}` · {d['page_count']}p / "
                    f"{d['chunk_count']} chunks *({tag})*"
                )
        else:
            st.info(
                "No documents indexed yet. Visit **University Knowledge Hub** to upload files "
                "or load the synthetic demonstration knowledge base."
            )

        st.markdown("**Recent Aggregated Query Activity**")
        recent_logs = db.get_query_logs(include_synthetic=True)[:6]
        if recent_logs:
            for item in recent_logs:
                badge = "Demo Sample" if item.get("is_synthetic") else "Live"
                st.markdown(
                    f"- `{str(item['timestamp'])[:16].replace('T', ' ')}` · "
                    f"**{item['query_category']}** ({item['supported_status']}) *[{badge}]*"
                )
        else:
            st.caption("No query logs recorded yet.")

    st.markdown(
        f'<div class="ep-disclaimer"><strong>Governance Notice:</strong> {INSTITUTIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def render_faculty_insights(
    config: AppConfig,
    analytics: AnalyticsService,
) -> None:
    """Render the privacy-preserving Faculty Insights analytics dashboard."""
    st.markdown(
        """
        <div class="ep-page-header">
            <h1>Faculty Insights Dashboard</h1>
            <p>Anonymised, aggregated institutional query analytics to identify recurring student
            support topics and knowledge base coverage gaps.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Privacy & Data Labelling Notice:** Individual student identities and private "
        "conversation transcripts are **never** exposed in this dashboard. Synthetic sample "
        "records are explicitly tagged and can be toggled on or off below."
    )
    if config.public_demo_mode:
        st.caption(
            "🔒 **Public Demo Mode (Read-Only):** Faculty analytics and aggregated CSV exports "
            "are read-only for public visitors."
        )

    # Filter bar
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.2, 1.3, 1.1])
    today = datetime.now(timezone.utc).date()
    default_start = today - timedelta(days=30)

    with f_col1:
        start_date = st.date_input("From Date", value=default_start, key="fi_start")
    with f_col2:
        end_date = st.date_input("To Date", value=today, key="fi_end")
    with f_col3:
        category = st.selectbox(
            "Query Category",
            options=[
                "All",
                "Policy & Regulations",
                "Assessment & Deadlines",
                "Student Support & Services",
                "Course Concept Explanation",
                "Revision & Exam Prep",
            ],
            key="fi_category",
        )
    with f_col4:
        include_synthetic = st.checkbox(
            "Include Synthetic Demo Data",
            value=True,
            key="fi_synthetic",
        )

    insights = analytics.get_aggregated_insights(
        start_date=start_date.strftime("%Y-%m-%d") if start_date else None,
        end_date=end_date.strftime("%Y-%m-%d") if end_date else None,
        category=category,
        include_synthetic=include_synthetic,
    )
    summary = insights["summary"]

    # Summary KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Queries",
        summary["total_queries"],
        delta=f"{summary['live_count']} live / {summary['synthetic_count']} synthetic",
    )
    k2.metric("Avg Response Time", f"{summary['avg_response_time']} s")
    k3.metric(
        "Unsupported Queries",
        summary["unsupported_count"],
        delta=f"{summary['unsupported_rate_pct']}% of filtered",
        delta_color="inverse",
    )
    total_fb = summary["helpful_count"] + summary["unhelpful_count"]
    helpful_pct = round((summary["helpful_count"] / total_fb) * 100.0, 1) if total_fb else 0.0
    k4.metric("Helpful Rating", f"{helpful_pct}%", delta=f"{total_fb} total ratings")

    # Export & Synthetic data controls
    exp_c1, exp_c2 = st.columns([1.5, 3.5])
    with exp_c1:
        csv_bytes = analytics.build_export_csv(insights)
        st.download_button(
            label="📥 Export Aggregated CSV",
            data=csv_bytes,
            file_name="edupilot_faculty_insights_aggregated.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if summary["total_queries"] == 0:
        st.warning("No query telemetry matches the current filter selection.")
        return

    # 6 Interactive Plotly Charts
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.plotly_chart(
            charts.daily_query_trend_chart(insights["daily_df"]),
            use_container_width=True,
        )
    with r1_c2:
        st.plotly_chart(
            charts.category_distribution_chart(insights["category_df"]),
            use_container_width=True,
        )

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(
            charts.feedback_distribution_chart(insights["feedback_df"]),
            use_container_width=True,
        )
    with r2_c2:
        st.plotly_chart(
            charts.top_topics_chart(insights["topic_df"]),
            use_container_width=True,
        )

    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        st.plotly_chart(
            charts.document_usage_chart(insights["doc_usage_df"]),
            use_container_width=True,
        )
    with r3_c2:
        st.plotly_chart(
            charts.unsupported_trend_chart(insights["daily_df"]),
            use_container_width=True,
        )

    st.subheader("Aggregated Unsupported Query Themes (Knowledge Gap Signals)")
    if not insights["unsupported_df"].empty:
        st.dataframe(insights["unsupported_df"], use_container_width=True, hide_index=True)
    else:
        st.caption("No unsupported queries recorded in the current filter range.")
