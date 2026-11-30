"""Sidebar navigation and status indicator component for EduPilot AI."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config.settings import AppConfig, SUPPORTED_PROVIDERS
from services.rate_limiter import SessionRateLimiter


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


def render_sidebar(
    config: AppConfig,
    doc_count: int,
    rate_limiter: Optional[SessionRateLimiter] = None,
) -> str:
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
        access_mode = "Public Demo (Read-Only)" if config.public_demo_mode else "Local Full Access"

        quota_line = ""
        if is_live and rate_limiter is not None and rate_limiter.is_enforced():
            quota_line = (
                f"<div><strong>Session AI Quota:</strong> "
                f"{rate_limiter.remaining()} / {rate_limiter.limit} left</div>"
            )

        st.markdown(
            f"""
            <div style="font-size:0.78rem; color:#CBD5E1; line-height:1.6;">
                <div><strong>Provider:</strong> {provider_label}</div>
                <div><strong>Model:</strong> <code>{config.active_model}</code></div>
                <div><strong>Status:</strong> {mode_text}</div>
                <div><strong>Mode:</strong> {access_mode}</div>
                <div><strong>Indexed Docs:</strong> {doc_count}</div>
                {quota_line}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top:1.1rem; padding:0.65rem; border-radius:8px;
                        background:rgba(255,255,255,0.05); font-size:0.72rem; color:#94A3B8;">
                Portfolio &amp; Demonstration Platform.<br/>
                Not an officially deployed university system.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
