"""Plotly chart builders for EduPilot AI Faculty Insights & Evaluation views."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


NAVY = "#0F172A"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
SLATE = "#64748B"
AMBER = "#D97706"
CORAL = "#DC2626"


def _apply_clean_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NAVY, family="sans-serif")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=24, r=20, t=46, b=32),
        font=dict(color="#1E293B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=320,
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig


def daily_query_trend_chart(daily_df: pd.DataFrame) -> go.Figure:
    if daily_df.empty:
        return _apply_clean_layout(go.Figure(), "Daily Query Trend (No Data)")
    fig = px.line(
        daily_df,
        x="date",
        y="total_queries",
        markers=True,
        labels={"date": "Date", "total_queries": "Queries"},
    )
    fig.update_traces(line=dict(color=BLUE, width=2.5), marker=dict(size=7, color=NAVY))
    return _apply_clean_layout(fig, "1. Daily Query Trend")


def category_distribution_chart(category_df: pd.DataFrame) -> go.Figure:
    if category_df.empty:
        return _apply_clean_layout(go.Figure(), "Query Category Distribution (No Data)")
    fig = px.bar(
        category_df,
        x="count",
        y="category",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"count": "Queries", "category": ""},
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _apply_clean_layout(fig, "2. Query Category Distribution")


def feedback_distribution_chart(feedback_df: pd.DataFrame) -> go.Figure:
    if feedback_df.empty or feedback_df["count"].sum() == 0:
        return _apply_clean_layout(go.Figure(), "Helpful vs Unhelpful Feedback (No Data)")
    fig = px.pie(
        feedback_df,
        names="rating",
        values="count",
        hole=0.52,
        color="rating",
        color_discrete_map={"Helpful": TEAL, "Unhelpful": CORAL},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_clean_layout(fig, "3. Helpful vs Unhelpful Feedback")


def top_topics_chart(topic_df: pd.DataFrame) -> go.Figure:
    if topic_df.empty:
        return _apply_clean_layout(go.Figure(), "Top Queried Academic Topics (No Data)")
    fig = px.bar(
        topic_df,
        x="count",
        y="topic",
        orientation="h",
        color_discrete_sequence=[TEAL],
        labels={"count": "Frequency", "topic": ""},
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _apply_clean_layout(fig, "4. Top Queried Academic Topics")


def document_usage_chart(doc_usage_df: pd.DataFrame) -> go.Figure:
    if doc_usage_df.empty:
        return _apply_clean_layout(go.Figure(), "Document Retrieval Ranking (No Data)")
    fig = px.bar(
        doc_usage_df,
        x="retrievals",
        y="document",
        orientation="h",
        color_discrete_sequence=[NAVY],
        labels={"retrievals": "Cited Retrievals", "document": ""},
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _apply_clean_layout(fig, "5. Document Usage Ranking")


def unsupported_trend_chart(daily_df: pd.DataFrame) -> go.Figure:
    if daily_df.empty:
        return _apply_clean_layout(go.Figure(), "Unsupported Query Trend (No Data)")
    fig = px.area(
        daily_df,
        x="date",
        y="unsupported_queries",
        labels={"date": "Date", "unsupported_queries": "Unsupported Queries"},
    )
    fig.update_traces(line=dict(color=AMBER, width=2.2), fillcolor="rgba(217, 119, 6, 0.16)")
    return _apply_clean_layout(fig, "6. Unsupported Query Trend")
