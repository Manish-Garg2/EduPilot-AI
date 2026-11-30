"""SQLite Database Manager for EduPilot AI.

Provides thread-safe, parameterised SQLite operations for:
- Document registry & deduplication
- Anonymised query telemetry
- User feedback logging
- RAG evaluation run storage
- Non-secret governance configuration persistence
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional


SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DatabaseManager:
    """Manages SQLite connections, schema initialisation, and domain queries."""

    def __init__(self, db_path: Path | str, public_demo_mode: bool = False) -> None:
        self.db_path = Path(db_path)
        self.public_demo_mode = bool(public_demo_mode)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a SQLite connection with Row factory and foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Initialise database tables and indexes from schema.sql."""
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.get_connection() as conn:
            conn.executescript(schema_sql)

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def get_document_by_id(self, doc_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self, search_query: str = "") -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            if search_query.strip():
                pattern = f"%{search_query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE filename LIKE ? OR file_type LIKE ? OR status LIKE ?
                    ORDER BY upload_timestamp DESC, id DESC
                    """,
                    (pattern, pattern, pattern),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY upload_timestamp DESC, id DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def insert_document(
        self,
        filename: str,
        file_hash: str,
        file_type: str,
        file_size_bytes: int,
        page_count: int,
        chunk_count: int,
        status: str = "processed",
        error_message: Optional[str] = None,
        is_sample: bool = False,
        storage_path: Optional[str] = None,
        upload_timestamp: Optional[str] = None,
    ) -> int:
        ts = upload_timestamp or utc_now_iso()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (
                    filename, file_hash, file_type, file_size_bytes,
                    upload_timestamp, page_count, chunk_count, status,
                    error_message, is_sample, storage_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    file_hash,
                    file_type,
                    file_size_bytes,
                    ts,
                    page_count,
                    chunk_count,
                    status,
                    error_message,
                    1 if is_sample else 0,
                    storage_path,
                ),
            )
            return int(cur.lastrowid)

    def update_document_status(
        self,
        doc_id: int,
        page_count: int,
        chunk_count: int,
        status: str,
        error_message: Optional[str] = None,
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET page_count = ?, chunk_count = ?, status = ?, error_message = ?,
                    upload_timestamp = ?
                WHERE id = ?
                """,
                (page_count, chunk_count, status, error_message, utc_now_iso(), doc_id),
            )

    def delete_document(self, doc_id: int) -> bool:
        with self.get_connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_document_count(self) -> int:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'processed'"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Query Logs
    # ------------------------------------------------------------------
    def insert_query_log(
        self,
        session_id: str,
        query_text: str,
        query_category: str,
        topic: str = "General Academic",
        response_mode: str = "Detailed Learning",
        response_time: float = 0.0,
        retrieval_count: int = 0,
        top_similarity: float = 0.0,
        supported_status: str = "supported",
        cited_documents: Optional[List[str]] = None,
        is_synthetic: bool = False,
        timestamp: Optional[str] = None,
    ) -> int:
        ts = timestamp or utc_now_iso()
        cited_json = json.dumps(cited_documents or [])
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_logs (
                    session_id, query_text, query_category, topic, response_mode,
                    timestamp, response_time, retrieval_count, top_similarity,
                    supported_status, cited_documents, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    query_text,
                    query_category,
                    topic,
                    response_mode,
                    ts,
                    round(float(response_time), 4),
                    int(retrieval_count),
                    round(float(top_similarity), 4),
                    supported_status,
                    cited_json,
                    1 if is_synthetic else 0,
                ),
            )
            return int(cur.lastrowid)

    def get_query_logs(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        include_synthetic: bool = True,
    ) -> List[Dict[str, Any]]:
        clauses = ["1=1"]
        params: List[Any] = []
        if not include_synthetic:
            clauses.append("is_synthetic = 0")
        if start_date:
            clauses.append("substr(timestamp, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(timestamp, 1, 10) <= ?")
            params.append(end_date)
        if category and category != "All":
            clauses.append("query_category = ?")
            params.append(category)

        where_sql = " AND ".join(clauses)
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM query_logs WHERE {where_sql} ORDER BY timestamp DESC, id DESC",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

    def has_synthetic_telemetry(self) -> bool:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM query_logs WHERE is_synthetic = 1"
            ).fetchone()
            return bool(row and row["cnt"] > 0)

    def clear_synthetic_telemetry(self) -> None:
        if self.public_demo_mode:
            raise PermissionError("Telemetry modification is disabled in Public Demo Mode.")
        with self.get_connection() as conn:
            conn.execute("DELETE FROM feedback WHERE is_synthetic = 1")
            conn.execute("DELETE FROM query_logs WHERE is_synthetic = 1")

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------
    def insert_feedback(
        self,
        query_id: int,
        rating: str,
        feedback_text: Optional[str] = None,
        is_synthetic: bool = False,
        timestamp: Optional[str] = None,
    ) -> int:
        if rating not in ("helpful", "unhelpful"):
            raise ValueError("rating must be 'helpful' or 'unhelpful'")
        ts = timestamp or utc_now_iso()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (query_id, rating, feedback_text, timestamp, is_synthetic)
                VALUES (?, ?, ?, ?, ?)
                """,
                (query_id, rating, feedback_text, ts, 1 if is_synthetic else 0),
            )
            return int(cur.lastrowid)

    def get_feedback_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        include_synthetic: bool = True,
    ) -> List[Dict[str, Any]]:
        clauses = ["1=1"]
        params: List[Any] = []
        if not include_synthetic:
            clauses.append("f.is_synthetic = 0")
        if start_date:
            clauses.append("substr(f.timestamp, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(f.timestamp, 1, 10) <= ?")
            params.append(end_date)
        if category and category != "All":
            clauses.append("q.query_category = ?")
            params.append(category)

        where_sql = " AND ".join(clauses)
        with self.get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT f.*, q.query_category, q.topic, q.supported_status
                FROM feedback f
                JOIN query_logs q ON f.query_id = q.id
                WHERE {where_sql}
                ORDER BY f.timestamp DESC, f.id DESC
                """,
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Evaluation Results
    # ------------------------------------------------------------------
    def insert_evaluation_result(
        self,
        run_id: str,
        test_case_id: str,
        category: str,
        retrieval_result: str,
        retrieval_relevance_score: float,
        context_coverage_score: float,
        citation_result: str,
        unsupported_handling_result: str,
        groundedness_review: str,
        response_time: float,
        timestamp: Optional[str] = None,
    ) -> int:
        ts = timestamp or utc_now_iso()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluation_results (
                    run_id, test_case_id, category, retrieval_result,
                    retrieval_relevance_score, context_coverage_score,
                    citation_result, unsupported_handling_result,
                    groundedness_review, response_time, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    test_case_id,
                    category,
                    retrieval_result,
                    round(float(retrieval_relevance_score), 4),
                    round(float(context_coverage_score), 4),
                    citation_result,
                    unsupported_handling_result,
                    groundedness_review,
                    round(float(response_time), 4),
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def get_evaluation_results(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM evaluation_results WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evaluation_results ORDER BY timestamp DESC, id ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Governance Settings (Non-secret settings only!)
    # ------------------------------------------------------------------
    def set_setting(self, key: str, value: Any) -> None:
        if self.public_demo_mode:
            raise PermissionError("Global settings cannot be modified in Public Demo Mode.")
        lowered = key.lower()
        if any(secret_word in lowered for secret_word in ("key", "secret", "token", "password")):
            raise ValueError("Secrets or API keys must never be stored in SQLite.")
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO governance_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get_all_settings(self) -> Dict[str, Any]:
        with self.get_connection() as conn:
            rows = conn.execute("SELECT key, value FROM governance_settings").fetchall()
            result: Dict[str, Any] = {}
            for r in rows:
                try:
                    result[r["key"]] = json.loads(r["value"])
                except json.JSONDecodeError:
                    result[r["key"]] = r["value"]
            return result
