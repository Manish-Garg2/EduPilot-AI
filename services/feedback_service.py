"""User feedback recording service."""

from __future__ import annotations

from typing import Optional

from database.db import DatabaseManager


class FeedbackService:
    """Stores helpful/unhelpful ratings and optional qualitative notes."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def submit_feedback(
        self,
        query_id: int,
        rating: str,
        feedback_text: Optional[str] = None,
    ) -> int:
        if rating not in ("helpful", "unhelpful"):
            raise ValueError("Feedback rating must be 'helpful' or 'unhelpful'.")
        cleaned_text = (feedback_text or "").strip()[:500] or None
        return self.db.insert_feedback(
            query_id=query_id,
            rating=rating,
            feedback_text=cleaned_text,
            is_synthetic=False,
        )
