"""Privacy-preserving analytics service for Overview & Faculty Insights."""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from database.db import DatabaseManager


SYNTHETIC_TOPICS = [
    ("Policy & Regulations", "Academic Integrity & Plagiarism", "supported", ["sample_academic_policy.pdf"]),
    ("Policy & Regulations", "Late Submission Penalties", "supported", ["sample_academic_policy.pdf"]),
    ("Assessment & Deadlines", "Extension & Special Consideration", "supported", ["sample_assessment_guidelines.pdf"]),
    ("Assessment & Deadlines", "Rubric Weighting & Referencing", "supported", ["sample_assessment_guidelines.pdf"]),
    ("Student Support & Services", "Counselling & Accessibility Support", "supported", ["sample_student_support_faq.pdf"]),
    ("Student Support & Services", "Writing Centre & Tutoring", "supported", ["sample_student_support_faq.pdf"]),
    ("Course Concept Explanation", "Regression & Statistical Inference", "general_explanation", []),
    ("Revision & Exam Prep", "Exam Revision Strategies", "supported", ["sample_assessment_guidelines.pdf"]),
    ("Policy & Regulations", "Parking Permits & Campus Fees", "insufficient_evidence", []),
    ("Assessment & Deadlines", "Course-Specific Final Exam Venue", "insufficient_evidence", []),
]


class AnalyticsService:
    """Computes aggregated, anonymised institutional insights from SQLite telemetry."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def seed_synthetic_demo_data(self, num_records: int = 48) -> int:
        """Populate clearly flagged synthetic demonstration telemetry if not already present."""
        if self.db.has_synthetic_telemetry():
            return 0

        rng = random.Random(42)
        now = datetime.now(timezone.utc)
        inserted = 0

        for i in range(num_records):
            days_ago = rng.randint(0, 13)
            hours_ago = rng.randint(0, 23)
            ts = (now - timedelta(days=days_ago, hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cat, topic, status, cited = rng.choice(SYNTHETIC_TOPICS)
            mode = rng.choice(["Simple Explanation", "Detailed Learning", "Exam Preparation"])
            resp_time = round(rng.uniform(0.35, 2.45), 3)
            ret_count = rng.randint(2, 5) if status == "supported" else 0
            top_sim = round(rng.uniform(0.48, 0.86), 3) if status == "supported" else round(rng.uniform(0.12, 0.31), 3)

            qid = self.db.insert_query_log(
                session_id=f"demo-session-{(i % 9) + 1:02d}",
                query_text=f"[Synthetic Demo Query #{i + 1}] {topic}",
                query_category=cat,
                topic=topic,
                response_mode=mode,
                response_time=resp_time,
                retrieval_count=ret_count,
                top_similarity=top_sim,
                supported_status=status,
                cited_documents=cited,
                is_synthetic=True,
                timestamp=ts,
            )
            inserted += 1

            # Add synthetic feedback for ~75% of queries
            if rng.random() < 0.75:
                if status == "insufficient_evidence":
                    rating = "helpful" if rng.random() < 0.55 else "unhelpful"
                else:
                    rating = "helpful" if rng.random() < 0.86 else "unhelpful"
                self.db.insert_feedback(
                    query_id=qid,
                    rating=rating,
                    feedback_text=None,
                    is_synthetic=True,
                    timestamp=ts,
                )

        return inserted

    def get_overview_metrics(self, active_session_count: int = 1) -> Dict[str, Any]:
        """Compute KPI summary metrics for the landing dashboard."""
        doc_count = self.db.get_document_count()
        logs = self.db.get_query_logs(include_synthetic=True)
        feedbacks = self.db.get_feedback_records(include_synthetic=True)

        live_logs = [l for l in logs if not l.get("is_synthetic")]
        synthetic_logs = [l for l in logs if l.get("is_synthetic")]

        helpful = sum(1 for f in feedbacks if f["rating"] == "helpful")
        total_fb = len(feedbacks)
        helpful_pct = round((helpful / total_fb) * 100.0, 1) if total_fb else 0.0

        unique_sessions = len({l["session_id"] for l in live_logs})
        display_sessions = max(active_session_count, unique_sessions)

        return {
            "uploaded_documents": doc_count,
            "total_questions": len(logs),
            "live_questions": len(live_logs),
            "synthetic_questions": len(synthetic_logs),
            "active_sessions": display_sessions,
            "feedback_helpful_pct": helpful_pct,
            "feedback_total": total_fb,
            "has_synthetic_data": len(synthetic_logs) > 0,
        }

    def get_aggregated_insights(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: str = "All",
        include_synthetic: bool = True,
    ) -> Dict[str, Any]:
        """Return privacy-safe aggregated datasets for Faculty Insights charts & CSV export."""
        logs = self.db.get_query_logs(
            start_date=start_date,
            end_date=end_date,
            category=category,
            include_synthetic=include_synthetic,
        )
        feedbacks = self.db.get_feedback_records(
            start_date=start_date,
            end_date=end_date,
            category=category,
            include_synthetic=include_synthetic,
        )

        total_queries = len(logs)
        avg_response_time = (
            round(sum(float(l["response_time"]) for l in logs) / total_queries, 2)
            if total_queries
            else 0.0
        )
        unsupported_count = sum(
            1 for l in logs if l["supported_status"] == "insufficient_evidence"
        )
        helpful_count = sum(1 for f in feedbacks if f["rating"] == "helpful")
        unhelpful_count = sum(1 for f in feedbacks if f["rating"] == "unhelpful")

        # 1. Daily query trend & unsupported trend
        daily_counts: Dict[str, Dict[str, int]] = {}
        for l in logs:
            day = str(l["timestamp"])[:10]
            if day not in daily_counts:
                daily_counts[day] = {"date": day, "total_queries": 0, "unsupported_queries": 0}
            daily_counts[day]["total_queries"] += 1
            if l["supported_status"] == "insufficient_evidence":
                daily_counts[day]["unsupported_queries"] += 1
        daily_df = pd.DataFrame(sorted(daily_counts.values(), key=lambda x: x["date"]))

        # 2. Category distribution
        cat_counter = Counter(l["query_category"] for l in logs)
        category_df = pd.DataFrame(
            [{"category": k, "count": v} for k, v in cat_counter.most_common()]
        )

        # 3. Top topics (anonymised topic labels, never raw student conversations)
        topic_counter = Counter(l["topic"] for l in logs)
        topic_df = pd.DataFrame(
            [{"topic": k, "count": v} for k, v in topic_counter.most_common(10)]
        )

        # 4. Document retrieval frequency
        doc_counter: Counter[str] = Counter()
        for l in logs:
            try:
                cited = json.loads(l.get("cited_documents") or "[]")
            except json.JSONDecodeError:
                cited = []
            for doc_name in cited:
                doc_counter[doc_name] += 1
        doc_usage_df = pd.DataFrame(
            [{"document": k, "retrievals": v} for k, v in doc_counter.most_common(10)]
        )

        # 5. Feedback distribution
        feedback_df = pd.DataFrame(
            [
                {"rating": "Helpful", "count": helpful_count},
                {"rating": "Unhelpful", "count": unhelpful_count},
            ]
        )

        # 6. Unsupported query themes (aggregated by category & topic only, no PII)
        unsupported_themes: Counter[Tuple[str, str]] = Counter(
            (l["query_category"], l["topic"])
            for l in logs
            if l["supported_status"] == "insufficient_evidence"
        )
        unsupported_df = pd.DataFrame(
            [
                {"category": cat_name, "topic": topic_name, "unsupported_count": cnt}
                for (cat_name, topic_name), cnt in unsupported_themes.most_common(10)
            ]
        )

        return {
            "summary": {
                "total_queries": total_queries,
                "avg_response_time": avg_response_time,
                "unsupported_count": unsupported_count,
                "unsupported_rate_pct": round((unsupported_count / total_queries) * 100.0, 1)
                if total_queries
                else 0.0,
                "helpful_count": helpful_count,
                "unhelpful_count": unhelpful_count,
                "synthetic_count": sum(1 for l in logs if l.get("is_synthetic")),
                "live_count": sum(1 for l in logs if not l.get("is_synthetic")),
            },
            "daily_df": daily_df,
            "category_df": category_df,
            "topic_df": topic_df,
            "doc_usage_df": doc_usage_df,
            "feedback_df": feedback_df,
            "unsupported_df": unsupported_df,
        }

    @staticmethod
    def build_export_csv(insights: Dict[str, Any]) -> bytes:
        """Build an aggregated, privacy-safe CSV report (no raw user conversations)."""
        rows: List[Dict[str, Any]] = []
        summary = insights["summary"]
        rows.append(
            {
                "section": "Summary",
                "dimension": "Total Queries",
                "label": "All Filtered Queries",
                "value": summary["total_queries"],
            }
        )
        rows.append(
            {
                "section": "Summary",
                "dimension": "Average Response Time (s)",
                "label": "Latency",
                "value": summary["avg_response_time"],
            }
        )
        rows.append(
            {
                "section": "Summary",
                "dimension": "Unsupported Query Rate (%)",
                "label": "Insufficient Evidence",
                "value": summary["unsupported_rate_pct"],
            }
        )

        for _, r in insights["category_df"].iterrows():
            rows.append(
                {
                    "section": "Category Distribution",
                    "dimension": "Category",
                    "label": r["category"],
                    "value": int(r["count"]),
                }
            )
        for _, r in insights["topic_df"].iterrows():
            rows.append(
                {
                    "section": "Top Topics",
                    "dimension": "Topic",
                    "label": r["topic"],
                    "value": int(r["count"]),
                }
            )
        for _, r in insights["doc_usage_df"].iterrows():
            rows.append(
                {
                    "section": "Document Retrieval Frequency",
                    "dimension": "Document",
                    "label": r["document"],
                    "value": int(r["retrievals"]),
                }
            )
        for _, r in insights["daily_df"].iterrows():
            rows.append(
                {
                    "section": "Daily Query Trend",
                    "dimension": r["date"],
                    "label": "Total / Unsupported",
                    "value": f"{int(r['total_queries'])} / {int(r['unsupported_queries'])}",
                }
            )

        export_df = pd.DataFrame(rows)
        return export_df.to_csv(index=False).encode("utf-8")
