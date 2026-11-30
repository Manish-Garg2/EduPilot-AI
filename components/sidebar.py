"""Sidebar navigation and status indicator component for EduPilot AI."""

from __future__ import annotations

import streamlit as st

from config.settings import AppConfig, SUPPORTED_PROVIDERS


NAV_ITEMS = [
    "Overview",
    "AI Study Assistant",
    "University Knowledge Hub",
    "Assessment Feedback",
    "Faculty Insights",
    "Responsible AI",
    "Settings",
]

NAV_LABELS = {
    "Overview": "🏠  Overview",
    "AI Study Assistant": "💬  AI Study Assistant",
    "University Knowledge Hub": "📚  University Knowledge Hub",
    "Assessment Feedback": "📝  Assessment Feedback",
    "Faculty Insights": "📊  Faculty Insights",
    "Responsible AI": "🛡️  Responsible AI",
    "Settings": "⚙️  Settings",
}


def render_sidebar(config: AppConfig, doc_count: int) -> str:
    """Render the deep-navy sidebar navigation and live configuration status."""
    with st.sidebar:
        st.markdown(
            """
            <div class="ep-brand">
                <div class="ep-brand-title">EduPilot AI</div>
                <div class="ep-brand-tagline">Intelligent Academic Support. Powered by Evidence.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Overview"

        selected = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["nav_page"]),
            format_func=lambda item: NAV_LABELS[item],
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("---")
        provider_label = SUPPORTED_PROVIDERS.get(config.llm_provider, config.llm_provider)
        is_live = config.is_provider_configured()
        mode_text = "Live API Ready" if is_live else "Demo Mode (No API Key)"

        st.markdown(
            f"""
            <div style="font-size:0.78rem; color:#CBD5E1; line-height:1.6;">
                <div><strong>Provider:</strong> {provider_label}</div>
                <div><strong>Model:</strong> <code>{config.active_model}</code></div>
                <div><strong>Status:</strong> {mode_text}</div>
                <div><strong>Indexed Docs:</strong> {doc_count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top:1.1rem; padding:0.65rem; border-radius:8px;
                        background:rgba(255,255,255,0.05); font-size:0.72rem; color:#94A3B8;">
                Portfolio & Demonstration Platform.<br/>
                Not an officially deployed university system.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
